//! The device, and the batching around the shader.

use crate::{Error, Model};
use bytemuck::{Pod, Zeroable};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use tkf_align::StateType;
use wgpu::util::DeviceExt;

/// Two sequences, and the model in the batch that scores them.
#[derive(Debug, Clone, Copy)]
pub struct Pair<'a> {
    /// The ancestor, as residue indices.
    pub x: &'a [usize],
    /// The descendant.
    pub y: &'a [usize],
    /// The position of its model in the slice given to the call.
    pub model: usize,
}

/// Which posteriors [`Gpu::forward_backward`] returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Output {
    /// The probability that each residue pair is aligned, one value per cell.
    Matches,
    /// The probability of every state at every cell.
    States,
}

/// One pair's results.
#[derive(Debug, Clone)]
pub struct PairResult {
    /// The log partition function, `ln P(x, y)`.
    pub log_prob: f64,
    /// `(lx+1, ly+1)` row-major for [`Output::Matches`], with row and column
    /// zero empty, or `(lx+1, ly+1, n)` for [`Output::States`].
    pub posteriors: Vec<f32>,
    /// The expected number of uses of each transition, `n` by `n`, from-to.
    pub expected_trans: Vec<f64>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BatchUniform {
    rows: u32,
    pad: u32,
    ring: u32,
    n_pairs: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StepUniform {
    k: u32,
    first_row: u32,
    n_rows: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PairUniform {
    lx: u32,
    ly: u32,
    x: u32,
    y: u32,
    model: u32,
    fwd: u32,
    post: u32,
    pad: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Shape {
    states: usize,
    symbols: usize,
    post: usize,
}

struct Pipelines {
    forward: wgpu::ComputePipeline,
    backward: wgpu::ComputePipeline,
}

/// A GPU with the shader's bindings laid out, and one compiled pair of
/// pipelines per model shape it has met.
///
/// Make one, share it between threads by reference, and drop it before the
/// process exits. NVIDIA's driver (seen with 545.23) can hang if one `Gpu` is
/// dropped while another thread is using a second one, and can crash at exit if
/// one is still alive, as it would be in a `static`.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    bindings: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    pipelines: Mutex<HashMap<Shape, std::sync::Arc<Pipelines>>>,
    chunk_bytes: u64,
}

/// The shader's workgroup size.
const WORKGROUP: u64 = 64;

/// How many storage buffers the shader binds.
const STORAGE_BUFFERS: u32 = 7;

/// Bytes in any one buffer per submission, unless one pair needs more. Large
/// enough to keep the card busy, small enough to leave room beside it and to
/// finish well inside a browser's watchdog.
const CHUNK_BYTES: u64 = 256 << 20;

fn new_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env())
}

/// One instance for the life of the process.
///
/// Destroying the last one unloads the Vulkan driver, and with NVIDIA's (seen
/// with 545.23) any thread that has used it then dies of a segmentation fault
/// when it ends, in `libEGL`'s cleanup of the thread's data.
#[cfg(not(target_arch = "wasm32"))]
fn instance() -> &'static wgpu::Instance {
    static INSTANCE: std::sync::OnceLock<wgpu::Instance> = std::sync::OnceLock::new();
    INSTANCE.get_or_init(new_instance)
}

/// There is no driver to unload in a browser, and an instance is not `Sync`.
#[cfg(target_arch = "wasm32")]
fn instance() -> wgpu::Instance {
    new_instance()
}

impl Gpu {
    /// The default high-performance adapter. The `WGPU_*` environment
    /// variables that `wgpu` defines are honored.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDevice`] if there is no adapter, or it refuses.
    pub async fn new() -> Result<Self, Error> {
        let adapter = instance()
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| Error::NoDevice(e.to_string()))?;
        Self::with_adapter(&adapter, adapter.limits()).await
    }

    /// A particular adapter, for a machine with several, and the limits to ask
    /// it for: `adapter.limits()` for all it has, or `wgpu::Limits::default()`
    /// for what every browser provides. Keep the adapter's instance for as long
    /// as the process runs, because some drivers do not survive being unloaded.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDevice`] if the adapter refuses a device, or the
    /// limits are too small for the shader.
    pub async fn with_adapter(
        adapter: &wgpu::Adapter,
        limits: wgpu::Limits,
    ) -> Result<Self, Error> {
        // WebGPU guarantees eight; an old Vulkan driver may not have them.
        let buffers = limits.max_storage_buffers_per_shader_stage;
        if buffers < STORAGE_BUFFERS {
            return Err(Error::NoDevice(format!(
                "{} allows a shader {buffers} storage buffers, and this one binds {STORAGE_BUFFERS}",
                adapter.get_info().name
            )));
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("tkf-gpu"),
                required_limits: limits,
                ..Default::default()
            })
            .await
            .map_err(|e| Error::NoDevice(e.to_string()))?;
        let entry =
            |binding: u32, ty: wgpu::BufferBindingType, dynamic: bool| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: dynamic,
                    min_binding_size: None,
                },
                count: None,
            };
        let uniform = wgpu::BufferBindingType::Uniform;
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let bindings = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tkf-gpu"),
            entries: &[
                entry(0, uniform, false),
                entry(1, uniform, true),
                entry(2, storage(true), false),
                entry(3, storage(true), false),
                entry(4, storage(true), false),
                entry(5, storage(false), false),
                entry(6, storage(false), false),
                entry(7, storage(false), false),
                entry(8, storage(false), false),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tkf-gpu"),
            bind_group_layouts: &[Some(&bindings)],
            immediate_size: 0,
        });
        Ok(Self {
            info: adapter.get_info(),
            device,
            queue,
            bindings,
            layout,
            pipelines: Mutex::new(HashMap::new()),
            chunk_bytes: CHUNK_BYTES,
        })
    }

    /// Limit each submission to about this many bytes in any one buffer, in
    /// place of 256 MiB. A larger batch is split, and a single pair that needs
    /// more still runs if the device allows it.
    #[must_use]
    pub fn with_submission_bytes(mut self, bytes: u64) -> Self {
        self.chunk_bytes = bytes;
        self
    }

    /// What the adapter calls itself.
    #[must_use]
    pub fn info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    /// `ln P(x, y)` for every pair, in linear memory.
    ///
    /// # Errors
    ///
    /// As [`Gpu::forward_backward`].
    pub async fn log_probs(&self, models: &[Model], pairs: &[Pair<'_>]) -> Result<Vec<f64>, Error> {
        let results = self.run(models, pairs, None).await?;
        Ok(results.into_iter().map(|r| r.log_prob).collect())
    }

    /// Partition functions, posteriors and expected transition counts for
    /// every pair. The models may differ in their numbers, as they do when
    /// each pair has its own branch length, but not in their states.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Impossible`] if a pair has probability zero,
    /// [`Error::TooLarge`] if one does not fit the device, and the other
    /// variants for inputs that disagree with each other.
    pub async fn forward_backward(
        &self,
        models: &[Model],
        pairs: &[Pair<'_>],
        output: Output,
    ) -> Result<Vec<PairResult>, Error> {
        self.run(models, pairs, Some(output)).await
    }

    async fn run(
        &self,
        models: &[Model],
        pairs: &[Pair<'_>],
        output: Option<Output>,
    ) -> Result<Vec<PairResult>, Error> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let first = models.first().ok_or(Error::Model(0))?;
        if let Some(m) = models.iter().position(|m| !m.same_shape(first)) {
            return Err(Error::Model(m));
        }
        for p in pairs {
            if p.model >= models.len() {
                return Err(Error::Model(p.model));
            }
            if let Some(&index) = p.x.iter().chain(p.y).find(|&&r| r >= first.symbols) {
                return Err(Error::Residue {
                    index,
                    symbols: first.symbols,
                });
            }
        }
        let batch = Batch {
            gpu: self,
            models,
            pairs,
            output,
            shape: Shape {
                states: first.n_states(),
                symbols: first.symbols,
                post: match output {
                    Some(Output::States) => first.n_states(),
                    _ => 1,
                },
            },
        };
        let mut results: Vec<Option<PairResult>> = vec![None; pairs.len()];
        for chunk in batch.chunks()? {
            for (&at, result) in chunk.iter().zip(batch.submit(&chunk).await?) {
                results[at] = Some(result);
            }
        }
        Ok(results.into_iter().flatten().collect())
    }

    fn pipelines(&self, shape: Shape) -> std::sync::Arc<Pipelines> {
        let mut cache = self
            .pipelines
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache
            .entry(shape)
            .or_insert_with(|| {
                let source = include_str!("shader.wgsl")
                    .replace("$N", &shape.states.to_string())
                    .replace("$A1", &shape.symbols.to_string())
                    .replace("$POST", &shape.post.to_string());
                let module = self
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("tkf-gpu"),
                        source: wgpu::ShaderSource::Wgsl(source.into()),
                    });
                let pipeline = |entry| {
                    self.device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(entry),
                            layout: Some(&self.layout),
                            module: &module,
                            entry_point: Some(entry),
                            compilation_options: Default::default(),
                            cache: None,
                        })
                };
                std::sync::Arc::new(Pipelines {
                    forward: pipeline("forward"),
                    backward: pipeline("backward"),
                })
            })
            .clone()
    }
}

/// One call's inputs, checked.
struct Batch<'a> {
    gpu: &'a Gpu,
    models: &'a [Model],
    pairs: &'a [Pair<'a>],
    output: Option<Output>,
    shape: Shape,
}

impl Batch<'_> {
    /// Words of forward table for a pair.
    fn fwd_words(&self, p: &Pair<'_>) -> u64 {
        let (lx, ly) = (p.x.len() as u64, p.y.len() as u64);
        let cells = match self.output {
            Some(_) => (lx + 1) * (ly + 1),
            None => 3 * (lx + 1),
        };
        cells * 2 * self.shape.states as u64
    }

    /// Words of output for a pair: its partition function, then posteriors.
    fn post_words(&self, p: &Pair<'_>) -> u64 {
        match self.output {
            Some(_) => 2 + (p.x.len() as u64 + 1) * (p.y.len() as u64 + 1) * self.shape.post as u64,
            None => 2,
        }
    }

    /// Words of the backward and the count buffer for that many rows in all.
    fn row_words(&self, rows: u64) -> (u64, u64) {
        let n = self.shape.states as u64;
        match self.output {
            Some(_) => (3 * rows * 2 * n, rows * n * n),
            None => (1, 1),
        }
    }

    /// The bytes between two entries of the step buffer.
    fn stride(&self) -> usize {
        let align = self.gpu.device.limits().min_uniform_buffer_offset_alignment;
        size_of::<StepUniform>().next_multiple_of(align as usize)
    }

    /// The largest buffer a submission needs, in bytes.
    fn bytes(&self, load: &Load) -> u64 {
        let (bwd, counts) = self.row_words(load.pairs * load.rows);
        let words = [
            load.fwd,
            load.post,
            bwd,
            counts,
            2 * load.models * self.models[0].weights.len() as u64,
            2 * self.shape.states as u64 + load.residues,
        ];
        (4 * words.into_iter().fold(0, u64::max))
            .max(load.pairs * size_of::<PairUniform>() as u64)
            .max(load.diagonals * self.stride() as u64)
    }

    /// The pairs in submissions that fit the device, longest first, so that
    /// pairs sweeping together are of similar size.
    fn chunks(&self) -> Result<Vec<Vec<usize>>, Error> {
        let limits = self.gpu.device.limits();
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size)
            // Offsets in the shader are u32 words.
            .min(4 * u64::from(u32::MAX));
        let budget = self.gpu.chunk_bytes.min(limit);
        // A dispatch covers every row of every pair, whatever its length.
        let most_cells = WORKGROUP * u64::from(limits.max_compute_workgroups_per_dimension);
        let mut order: Vec<usize> = (0..self.pairs.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.pairs[i].x.len() + self.pairs[i].y.len()));

        let mut chunks: Vec<Vec<usize>> = Vec::new();
        let mut load = Load::default();
        let mut models = HashSet::new();
        for i in order {
            let p = &self.pairs[i];
            let add = |to: Load, new_model: bool| Load {
                pairs: to.pairs + 1,
                rows: to.rows.max(p.x.len() as u64 + 1),
                diagonals: to.diagonals.max((p.x.len() + p.y.len()) as u64 + 1),
                fwd: to.fwd + self.fwd_words(p),
                post: to.post + self.post_words(p),
                residues: to.residues + (p.x.len() + p.y.len()) as u64,
                models: to.models + u64::from(new_model),
            };
            let mut with = add(load, !models.contains(&p.model));
            let full = self.bytes(&with) > budget || with.pairs * with.rows > most_cells;
            if chunks.is_empty() || full {
                with = add(Load::default(), true);
                let bytes = self.bytes(&with);
                if bytes > limit {
                    return Err(Error::TooLarge {
                        pair: i,
                        bytes,
                        limit,
                    });
                }
                chunks.push(Vec::new());
                models.clear();
            }
            load = with;
            models.insert(p.model);
            if let Some(c) = chunks.last_mut() {
                c.push(i);
            }
        }
        Ok(chunks)
    }

    async fn submit(&self, chunk: &[usize]) -> Result<Vec<PairResult>, Error> {
        let device = &self.gpu.device;
        let scopes = [
            wgpu::ErrorFilter::Internal,
            wgpu::ErrorFilter::OutOfMemory,
            wgpu::ErrorFilter::Validation,
        ]
        .map(|filter| device.push_error_scope(filter));
        let read = self.encode(chunk);
        // Innermost first, which is the order they must be popped in, and all
        // of them before the first await: `wgpu` panics if another call on this
        // device has pushed a scope of its own in between.
        let [internal, memory, validation] = scopes;
        let (validation, memory, internal) = (validation.pop(), memory.pop(), internal.pop());
        // Running out of memory also invalidates whatever used the buffer.
        let errors = [memory.await, internal.await, validation.await];
        if let Some(e) = errors.into_iter().flatten().next() {
            return Err(Error::Device(e.to_string()));
        }
        let (post, counts) = (
            self.fetch(&read.post).await?,
            self.fetch(&read.counts).await?,
        );
        self.collect(chunk, &read, &post, bytemuck::cast_slice(&counts))
    }

    /// Upload a chunk, sweep it forward and back, and copy the results out.
    fn encode(&self, chunk: &[usize]) -> Read {
        let (device, queue) = (&self.gpu.device, &self.gpu.queue);
        let pairs: Vec<&Pair<'_>> = chunk.iter().map(|&i| &self.pairs[i]).collect();
        let rows = pairs.iter().map(|p| p.x.len() + 1).max().unwrap_or(1);

        // Only the models this chunk uses, each once.
        let mut weights: Vec<[f32; 2]> = Vec::new();
        let mut placed: HashMap<usize, u32> = HashMap::new();
        let mut ints: Vec<u32> = Vec::new();
        ints.extend(self.models[0].types.iter().map(|&t| u32::from(t.code())));
        ints.extend(self.models[0].classes.iter().map(|&c| c as u32));
        let (mut fwd, mut post) = (0_u64, 0_u64);
        let mut table = Vec::with_capacity(pairs.len());
        for p in &pairs {
            let model = *placed.entry(p.model).or_insert_with(|| {
                let at = weights.len() as u32;
                weights.extend(&self.models[p.model].weights);
                at
            });
            let x = ints.len() as u32;
            ints.extend(p.x.iter().map(|&r| r as u32));
            let y = ints.len() as u32;
            ints.extend(p.y.iter().map(|&r| r as u32));
            table.push(PairUniform {
                lx: p.x.len() as u32,
                ly: p.y.len() as u32,
                x,
                y,
                model,
                fwd: fwd as u32,
                post: post as u32,
                pad: 0,
            });
            fwd += self.fwd_words(p);
            post += self.post_words(p);
        }

        // One uniform per anti-diagonal: the rows any pair has on it.
        let last = pairs
            .iter()
            .map(|p| p.x.len() + p.y.len())
            .max()
            .unwrap_or(0);
        let stride = self.stride();
        let mut steps = vec![0_u8; stride * (last + 1)];
        let mut widths = Vec::with_capacity(last + 1);
        for k in 0..=last {
            let on = pairs.iter().filter(|p| k <= p.x.len() + p.y.len());
            let first = on
                .clone()
                .map(|p| k.saturating_sub(p.y.len()))
                .min()
                .unwrap_or(0);
            let end = on.map(|p| k.min(p.x.len()) + 1).max().unwrap_or(1);
            let step = StepUniform {
                k: k as u32,
                first_row: first as u32,
                n_rows: (end - first) as u32,
                pad: 0,
            };
            steps[k * stride..][..size_of::<StepUniform>()]
                .copy_from_slice(bytemuck::bytes_of(&step));
            widths.push(step.n_rows);
        }

        let init = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let zeroed = |label, words: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 4 * words.max(1),
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as Use;
        let batch = BatchUniform {
            rows: rows as u32,
            pad: 0,
            ring: u32::from(self.output.is_none()),
            n_pairs: pairs.len() as u32,
        };
        let (bwd_words, count_words) = self.row_words((pairs.len() * rows) as u64);
        let post_buffer = zeroed("post", post, Use::STORAGE | Use::COPY_SRC);
        let count_buffer = zeroed("counts", count_words, Use::STORAGE | Use::COPY_SRC);
        let step_buffer = init("steps", &steps, Use::UNIFORM);
        let buffers = [
            init("pairs", bytemuck::cast_slice(&table), Use::STORAGE),
            init("ints", bytemuck::cast_slice(&ints), Use::STORAGE),
            init("weights", bytemuck::cast_slice(&weights), Use::STORAGE),
            zeroed("forward", fwd, Use::STORAGE),
            zeroed("backward", bwd_words, Use::STORAGE),
        ];
        let batch_buffer = init("batch", bytemuck::bytes_of(&batch), Use::UNIFORM);
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: batch_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &step_buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(size_of::<StepUniform>() as u64),
                }),
            },
        ];
        let storage = buffers.iter().chain([&post_buffer, &count_buffer]);
        entries.extend(storage.zip(2..).map(|(b, binding)| wgpu::BindGroupEntry {
            binding,
            resource: b.as_entire_binding(),
        }));
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tkf-gpu"),
            layout: &self.gpu.bindings,
            entries: &entries,
        });

        let pipelines = self.gpu.pipelines(self.shape);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            let mut sweep = |pipeline, k: usize| {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[(k * stride) as u32]);
                let cells = widths[k] * pairs.len() as u32;
                pass.dispatch_workgroups(cells.div_ceil(WORKGROUP as u32), 1, 1);
            };
            (0..=last).for_each(|k| sweep(&pipelines.forward, k));
            if self.output.is_some() {
                (0..=last).rev().for_each(|k| sweep(&pipelines.backward, k));
            }
        }
        let mut copy_out = |from: &wgpu::Buffer| {
            let to = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: from.size(),
                usage: Use::COPY_DST | Use::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(from, 0, &to, 0, from.size());
            to
        };
        let (post, counts) = (copy_out(&post_buffer), copy_out(&count_buffer));
        queue.submit([encoder.finish()]);
        Read {
            post,
            counts,
            table,
            rows,
        }
    }

    async fn fetch(&self, buffer: &wgpu::Buffer) -> Result<Vec<u32>, Error> {
        let (tell, told) = futures_channel::oneshot::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            // The receiver is only gone if the caller dropped the future.
            let _ = tell.send(r);
        });
        // Drives the callback natively; a browser drives it by itself.
        #[cfg(not(target_arch = "wasm32"))]
        self.gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Device(e.to_string()))?;
        told.await
            .map_err(|e| Error::Device(e.to_string()))?
            .map_err(|e| Error::Device(e.to_string()))?;
        let view = buffer
            .get_mapped_range(..)
            .map_err(|e| Error::Device(e.to_string()))?;
        Ok(bytemuck::pod_collect_to_vec(&view))
    }

    fn collect(
        &self,
        chunk: &[usize],
        read: &Read,
        post: &[u32],
        counts: &[f32],
    ) -> Result<Vec<PairResult>, Error> {
        let n = self.shape.states;
        let mut out = Vec::with_capacity(chunk.len());
        for (at, (&pair, p)) in chunk.iter().zip(&read.table).enumerate() {
            let words = self.post_words(&self.pairs[pair]) as usize;
            let mine = &post[p.post as usize..][..words];
            let (z, scale) = (f64::from(f32::from_bits(mine[0])), mine[1] as i32);
            if !(z > 0.0 && z.is_finite()) {
                return Err(Error::Impossible { pair });
            }
            let mut expected_trans = Vec::new();
            if self.output.is_some() {
                expected_trans = vec![0.0; n * n];
                let rows = &counts[at * read.rows * n * n..][..(p.lx as usize + 1) * n * n];
                for row in rows.chunks_exact(n * n) {
                    for (sum, &c) in expected_trans.iter_mut().zip(row) {
                        *sum += f64::from(c);
                    }
                }
            }
            out.push(PairResult {
                log_prob: z.ln() + f64::from(scale) * std::f64::consts::LN_2,
                posteriors: mine[2..].iter().map(|&w| f32::from_bits(w)).collect(),
                expected_trans,
            });
        }
        Ok(out)
    }
}

/// What a submission has to hold: words, except for the first three, and the
/// number of distinct models.
#[derive(Clone, Copy, Default)]
struct Load {
    pairs: u64,
    rows: u64,
    diagonals: u64,
    fwd: u64,
    post: u64,
    residues: u64,
    models: u64,
}

/// A submitted chunk's buffers, waiting to be read.
struct Read {
    post: wgpu::Buffer,
    counts: wgpu::Buffer,
    table: Vec<PairUniform>,
    rows: usize,
}

const _: () = assert!(StateType::Start as u8 == 0 && StateType::End as u8 == 4);
