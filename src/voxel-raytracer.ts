// @ts-nocheck
/**
 * WebGPU Ray-Traced Micro-Voxel Engine
 * Optimized for low-end PCs - 128x64x128 micro-voxel grid
 */

const VOXEL_GRID_X = 256;
const VOXEL_GRID_Y = 128;
const VOXEL_GRID_Z = 256;
const VOXEL_SCALE = 0.125;

export interface CameraState {
  position: [number, number, number];
  yaw: number;
  pitch: number;
  fov: number;
}

export let camera: CameraState = {
  position: [32, 12, 32],
  yaw: 0.8,
  pitch: -0.4,
  fov: Math.PI / 2.2,
};

let keys: Record<string, boolean> = {};
let mouseLocked = false;

export class VoxelRaytracer {
  device: GPUDevice | null = null;
  context: GPUCanvasContext | null = null;
  pipeline: GPURenderPipeline | null = null;
  bindGroup: GPUBindGroup | null = null;
  cameraBuffer: GPUBuffer | null = null;
  voxelTexture: GPUTexture | null = null;
  voxelTextureView: GPUTextureView | null = null;
  sampler: GPUSampler | null = null;
  width = 0;
  height = 0;
  initialized = false;

  async init(canvas: HTMLCanvasElement): Promise<boolean> {
    if (!navigator.gpu) {
      throw new Error("WebGPU is not supported in this browser.");
    }

    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    if (!adapter) {
      throw new Error("Failed to get WebGPU adapter.");
    }

    this.device = await adapter.requestDevice({
      requiredFeatures: [],
      requiredLimits: {},
    });

    this.context = canvas.getContext("webgpu");
    if (!this.context) {
      throw new Error("Failed to get WebGPU context.");
    }

    this.width = canvas.width;
    this.height = canvas.height;

    const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: canvasFormat,
      alphaMode: "opaque",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    // Generate voxel world
    const voxelData = this.generateVoxelWorld(VOXEL_GRID_X, VOXEL_GRID_Y, VOXEL_GRID_Z);

    const textureSize: GPUExtent3D = {
      width: VOXEL_GRID_X,
      height: VOXEL_GRID_Y,
      depthOrArrayLayers: VOXEL_GRID_Z,
    };

    this.voxelTexture = this.device.createTexture({
      label: "Voxel Texture",
      size: textureSize,
      dimension: "3d",
      format: "r8uint",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    this.device.queue.writeTexture(
      { texture: this.voxelTexture },
      voxelData,
      {
        bytesPerRow: VOXEL_GRID_X,
        rowsPerImage: VOXEL_GRID_Y,
      },
      textureSize
    );

    this.voxelTextureView = this.voxelTexture.createView();

    this.sampler = this.device.createSampler({
      magFilter: "nearest",
      minFilter: "nearest",
      mipmapFilter: "nearest",
    });

    // Camera uniform buffer (16 floats = 64 bytes)
    this.cameraBuffer = this.device.createBuffer({
      label: "Camera Buffer",
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.updateCameraBuffer();

    // Load shader
    const response = await fetch("/shader.wgsl");
    const shaderCode = await response.text();

    const shaderModule = this.device.createShaderModule({
      label: "Voxel Shader",
      code: shaderCode,
    });

    // Bind group layout
    const bindGroupLayout = this.device.createBindGroupLayout({
      label: "Bind Group Layout",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: {
            sampleType: "uint",
            viewDimension: "3d",
          },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "non-filtering" },
        },
      ],
    });

    // Bind group
    this.bindGroup = this.device.createBindGroup({
      label: "Bind Group",
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.cameraBuffer } },
        { binding: 1, resource: this.voxelTextureView },
        { binding: 2, resource: this.sampler },
      ],
    });

    const pipelineLayout = this.device.createPipelineLayout({
      label: "Pipeline Layout",
      bindGroupLayouts: [bindGroupLayout],
    });

    this.pipeline = this.device.createRenderPipeline({
      label: "Render Pipeline",
      layout: pipelineLayout,
      vertex: {
        module: shaderModule,
        entryPoint: "vs_main",
        buffers: [],
      },
      fragment: {
        module: shaderModule,
        entryPoint: "fs_main",
        targets: [
          {
            format: canvasFormat,
            blend: {
              color: { operation: "add", srcFactor: "one", dstFactor: "zero" },
              alpha: { operation: "add", srcFactor: "one", dstFactor: "zero" },
            },
            writeMask: GPUColorWrite.ALL,
          },
        ],
      },
      primitive: {
        topology: "triangle-list",
        cullMode: "back",
      },
    });

    this.initialized = true;
    return true;
  }

  updateCameraBuffer() {
    if (!this.device || !this.cameraBuffer) return;

    const aspect = this.width / this.height;
    const time = performance.now() / 1000.0;

    const data = new Float32Array([
      camera.position[0],
      camera.position[1],
      camera.position[2],
      camera.pitch,
      camera.yaw,
      camera.fov,
      aspect,
      time,
      this.width,
      this.height,
      0,
      0,
      0,
      0,
      0,
      0,
    ]);

    this.device.queue.writeBuffer(this.cameraBuffer, 0, data);
  }

  render() {
    if (!this.initialized || !this.device || !this.context || !this.pipeline || !this.bindGroup) return;

    this.updateCameraBuffer();

    const commandEncoder = this.device.createCommandEncoder({
      label: "Render Encoder",
    });

    const textureView = this.context.getCurrentTexture().createView();

    const renderPass = commandEncoder.beginRenderPass({
      label: "Render Pass",
      colorAttachments: [
        {
          view: textureView,
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });

    renderPass.setPipeline(this.pipeline);
    renderPass.setBindGroup(0, this.bindGroup);
    renderPass.draw(3, 1, 0, 0);
    renderPass.end();

    this.device.queue.submit([commandEncoder.finish()]);
  }

  resize(width: number, height: number) {
    this.width = width;
    this.height = height;
  }

  generateVoxelWorld(sx: number, sy: number, sz: number): Uint8Array {
    const data = new Uint8Array(sx * sy * sz);

    // Terrain generation
    for (let x = 0; x < sx; x++) {
      for (let z = 0; z < sz; z++) {
        const xf = x;
        const zf = z;

        // Multi-octave terrain (frequencies halved for 2x grid resolution)
        const height = Math.max(
          1,
          Math.min(
            sy - 4,
            Math.floor(
              Math.sin(xf * 0.02) * Math.cos(zf * 0.02) * 12 +
              Math.sin(xf * 0.04) * Math.sin(zf * 0.04) * 6 +
              Math.sin(xf * 0.01 + zf * 0.015) * 8 +
              Math.sin(xf * 0.075 + zf * 0.06) * 2 +
              44
            )
          )
        );

        for (let y = 0; y <= height; y++) {
          const idx = x * sy * sz + y * sz + z;
          if (y === height) {
            if (y > 80) {
              data[idx] = 7; // snow
            } else if (y < 20) {
              data[idx] = 8; // sand
            } else {
              data[idx] = 1; // grass
            }
          } else if (y > height - 3) {
            data[idx] = 2; // dirt
          } else {
            data[idx] = 3; // stone
          }
        }

        // Water
        const waterLevel = 24;
        if (height < waterLevel) {
          for (let y = height + 1; y <= waterLevel; y++) {
            const idx = x * sy * sz + y * sz + z;
            if (idx < data.length) {
              data[idx] = 4; // water
            }
          }
        }
      }
    }

    // Build Japanese Temple, Torii, Sakura, Pond, Wheat Fields
    this.buildJapaneseScene(data, sx, sy, sz);

    return data;
  }

  buildJapaneseScene(data: Uint8Array, sx: number, sy: number, sz: number) {
    const cx = 128;
    const cz = 128;
    const groundH = this.findGroundHeight(data, sx, sy, sz, cx, cz);

    // === POND ===
    this.buildPond(data, sx, sy, sz, cx - 40, cz + 20, 36, 24);

    // === STONE PATH ===
    this.buildStonePath(data, sx, sy, sz, cx, cz, cx - 20, cz + 40); // path from temple toward pond/torii

    // === TORII GATE ===
    this.buildToriiGate(data, sx, sy, sz, cx - 20, groundH + 1, cz + 40);

    // === JAPANESE TEMPLE ===
    this.buildTemple(data, sx, sy, sz, cx, groundH + 1, cz);

    // === STONE LANTERNS ===
    this.buildLantern(data, sx, sy, sz, cx + 20, groundH + 1, cz + 8);
    this.buildLantern(data, sx, sy, sz, cx - 20, groundH + 1, cz + 8);
    this.buildLantern(data, sx, sy, sz, cx + 20, groundH + 1, cz - 8);
    this.buildLantern(data, sx, sy, sz, cx - 20, groundH + 1, cz - 8);

    // === WOODEN FENCE ===
    this.buildFence(data, sx, sy, sz, cx, groundH + 1, cz, 28);

    // === WHEAT/RICE FIELDS ===
    this.buildWheatField(data, sx, sy, sz, cx - 60, cz - 50, 30, 40);
    this.buildWheatField(data, sx, sy, sz, cx + 30, cz - 60, 35, 35);

    // === SAKURA TREES ===
    this.buildSakuraTree(data, sx, sy, sz, cx + 35, this.findGroundHeight(data, sx, sy, sz, cx + 35, cz + 25), cz + 25);
    this.buildSakuraTree(data, sx, sy, sz, cx - 30, this.findGroundHeight(data, sx, sy, sz, cx - 30, cz + 35), cz + 35);
    this.buildSakuraTree(data, sx, sy, sz, cx + 45, this.findGroundHeight(data, sx, sy, sz, cx + 45, cz - 20), cz - 20);
    this.buildSakuraTree(data, sx, sy, sz, cx - 45, this.findGroundHeight(data, sx, sy, sz, cx - 45, cz - 15), cz - 15);
    this.buildSakuraTree(data, sx, sy, sz, cx - 55, this.findGroundHeight(data, sx, sy, sz, cx - 55, cz + 45), cz + 45);
    this.buildSakuraTree(data, sx, sy, sz, cx + 55, this.findGroundHeight(data, sx, sy, sz, cx + 55, cz + 50), cz + 50);

    // === PINE TREES ===
    this.buildPineTree(data, sx, sy, sz, cx - 50, this.findGroundHeight(data, sx, sy, sz, cx - 50, cz - 30), cz - 30);
    this.buildPineTree(data, sx, sy, sz, cx + 60, this.findGroundHeight(data, sx, sy, sz, cx + 60, cz - 40), cz - 40);

    // === STONE STEPS TO TEMPLE ===
    this.buildSteps(data, sx, sy, sz, cx, groundH + 1, cz + 14, 6, 6); // steps leading up to temple entrance
  }

  buildTemple(data: Uint8Array, sx: number, sy: number, sz: number, cx: number, baseY: number, cz: number) {
    // Stone foundation
    for (let x = cx - 16; x <= cx + 16; x++) {
      for (let z = cz - 14; z <= cz + 14; z++) {
        for (let y = baseY; y <= baseY + 2; y++) {
          const idx = x * sy * sz + y * sz + z;
          if (idx < data.length) data[idx] = 9; // stone
        }
      }
    }

    // Main wooden structure (1st floor)
    for (let x = cx - 14; x <= cx + 14; x++) {
      for (let z = cz - 12; z <= cz + 12; z++) {
        for (let y = baseY + 3; y <= baseY + 14; y++) {
          const idx = x * sy * sz + y * sz + z;
          if (idx >= data.length) continue;
          // Walls
          const isWall = x === cx - 14 || x === cx + 14 || z === cz - 12 || z === cz + 12;
          const isEntrance = z === cz + 12 && x >= cx - 3 && x <= cx + 3 && y < baseY + 10;
          if (isWall && !isEntrance) {
            data[idx] = (y === baseY + 10 || y === baseY + 11) ? 9 : 5; // wood walls, stone at top trim
          }
        }
      }
    }

    // Corner pillars (red, slightly thicker)
    const pillars = [[cx - 14, cz - 12], [cx + 14, cz - 12], [cx - 14, cz + 12], [cx + 14, cz + 12]];
    for (const [px, pz] of pillars) {
      for (let y = baseY; y <= baseY + 20; y++) {
        const idx = px * sy * sz + y * sz + pz;
        if (idx < data.length) data[idx] = 5; // dark wood
      }
    }

    // 1st floor curved roof (irimoya style)
    for (let y = baseY + 15; y <= baseY + 18; y++) {
      const layer = y - (baseY + 15);
      const extend = 6 - layer;
      for (let x = cx - 14 - extend; x <= cx + 14 + extend; x++) {
        for (let z = cz - 12 - extend; z <= cz + 12 + extend; z++) {
          const idx = x * sy * sz + y * sz + z;
          if (idx < data.length) {
            const isEdge = x === cx - 14 - extend || x === cx + 14 + extend || z === cz - 12 - extend || z === cz + 12 + extend;
            data[idx] = isEdge ? 5 : 5; // all wood, edges could be dark
          }
        }
      }
    }

    // 2nd floor (smaller)
    for (let x = cx - 10; x <= cx + 10; x++) {
      for (let z = cz - 8; z <= cz + 8; z++) {
        for (let y = baseY + 19; y <= baseY + 26; y++) {
          const idx = x * sy * sz + y * sz + z;
          if (idx >= data.length) continue;
          const isWall = x === cx - 10 || x === cx + 10 || z === cz - 8 || z === cz + 8;
          if (isWall) data[idx] = 5; // wood
        }
      }
    }

    // 2nd floor roof (curved, smaller)
    for (let y = baseY + 27; y <= baseY + 30; y++) {
      const layer = y - (baseY + 27);
      const extend = 5 - layer;
      for (let x = cx - 10 - extend; x <= cx + 10 + extend; x++) {
        for (let z = cz - 8 - extend; z <= cz + 8 + extend; z++) {
          const idx = x * sy * sz + y * sz + z;
          if (idx < data.length) data[idx] = 5; // wood roof
        }
      }
    }

    // 3rd floor (top, very small)
    for (let x = cx - 6; x <= cx + 6; x++) {
      for (let z = cz - 4; z <= cz + 4; z++) {
        for (let y = baseY + 31; y <= baseY + 34; y++) {
          const idx = x * sy * sz + y * sz + z;
          if (idx >= data.length) continue;
          const isWall = x === cx - 6 || x === cx + 6 || z === cz - 4 || z === cz + 4;
          if (isWall) data[idx] = 5;
        }
      }
    }

    // Top roof (sorin/spire base)
    for (let y = baseY + 35; y <= baseY + 38; y++) {
      const layer = y - (baseY + 35);
      const extend = 4 - layer;
      for (let x = cx - 6 - extend; x <= cx + 6 + extend; x++) {
        for (let z = cz - 4 - extend; z <= cz + 4 + extend; z++) {
          const idx = x * sy * sz + y * sz + z;
          if (idx < data.length) data[idx] = 5;
        }
      }
    }

    // Spire (golden top)
    for (let y = baseY + 39; y <= baseY + 46; y++) {
      const idx = cx * sy * sz + y * sz + cz;
      if (idx < data.length) data[idx] = 8; // gold/sand color
    }
    // Spire rings
    for (let y = baseY + 41; y <= baseY + 44; y += 2) {
      for (let x = cx - 2; x <= cx + 2; x++) {
        for (let z = cz - 2; z <= cz + 2; z++) {
          if (x === cx && z === cz) continue;
          const idx = x * sy * sz + y * sz + z;
          if (idx < data.length) data[idx] = 8;
        }
      }
    }
  }

  buildToriiGate(data: Uint8Array, sx: number, sy: number, sz: number, cx: number, baseY: number, cz: number) {
    // Two vertical pillars
    const leftPillar = cx - 6;
    const rightPillar = cx + 6;

    // Main pillars (tall, red)
    for (let y = baseY; y <= baseY + 28; y++) {
      // Left pillar
      let idx = leftPillar * sy * sz + y * sz + cz;
      if (idx < data.length) data[idx] = 11; // red torii
      idx = (leftPillar + 1) * sy * sz + y * sz + cz;
      if (idx < data.length) data[idx] = 11;

      // Right pillar
      idx = rightPillar * sy * sz + y * sz + cz;
      if (idx < data.length) data[idx] = 11;
      idx = (rightPillar - 1) * sy * sz + y * sz + cz;
      if (idx < data.length) data[idx] = 11;
    }

    // Black stone bases
    for (let x = leftPillar - 1; x <= leftPillar + 2; x++) {
      for (let z = cz - 2; z <= cz + 2; z++) {
        for (let y = baseY; y <= baseY + 1; y++) {
          const idx = x * sy * sz + y * sz + z;
          if (idx < data.length) data[idx] = 9;
        }
      }
    }
    for (let x = rightPillar - 2; x <= rightPillar + 1; x++) {
      for (let z = cz - 2; z <= cz + 2; z++) {
        for (let y = baseY; y <= baseY + 1; y++) {
          const idx = x * sy * sz + y * sz + z;
          if (idx < data.length) data[idx] = 9;
        }
      }
    }

    // Lower crossbeam (nuki) - straight
    for (let x = leftPillar; x <= rightPillar; x++) {
      const y = baseY + 16;
      const idx = x * sy * sz + y * sz + cz;
      if (idx < data.length) data[idx] = 11; // red
    }

    // Upper crossbeam (kasagi) - curved upward
    for (let x = leftPillar - 4; x <= rightPillar + 4; x++) {
      const dx = x - cx;
      const curve = Math.abs(dx) * 0.3; // curves up at ends
      const y = Math.floor(baseY + 24 + curve);
      const idx = x * sy * sz + y * sz + cz;
      if (idx < data.length) data[idx] = 11; // red
      // Thicker beam
      const idx2 = x * sy * sz + (y + 1) * sz + cz;
      if (idx2 < data.length) data[idx2] = 11;
    }

    // Plaque (gaku) between pillars at top
    for (let x = cx - 2; x <= cx + 2; x++) {
      for (let y = baseY + 20; y <= baseY + 23; y++) {
        const idx = x * sy * sz + y * sz + cz;
        if (idx < data.length) data[idx] = 15; // white paper/plaster
      }
    }
  }

  buildSakuraTree(data: Uint8Array, sx: number, sy: number, sz: number, tx: number, baseY: number, tz: number) {
    if (baseY <= 0 || baseY >= sy - 20) return;

    // Dark brown trunk with slight curve
    const trunkHeight = 14;
    for (let h = 0; h < trunkHeight; h++) {
      const curveX = Math.floor(Math.sin(h * 0.2) * 1.5);
      const px = tx + curveX;
      const py = baseY + h;
      // Thick trunk (2x2)
      for (let ox = 0; ox <= 1; ox++) {
        for (let oz = 0; oz <= 1; oz++) {
          const idx = (px + ox) * sy * sz + py * sz + (tz + oz);
          if (idx < data.length) data[idx] = 5; // dark wood
        }
      }
    }

    // Branches
    const branchStart = baseY + 8;
    for (let b = 0; b < 6; b++) {
      const angle = (b / 6) * Math.PI * 2;
      const len = 4 + Math.floor(((x * 13 + z * 7) % 17) / 17 * 4);
      const bx = Math.cos(angle);
      const bz = Math.sin(angle);
      for (let l = 0; l < len; l++) {
        const px = Math.floor(tx + 0.5 + bx * l);
        const pz = Math.floor(tz + 0.5 + bz * l);
        const py = branchStart + Math.floor(l * 0.5);
        const idx = px * sy * sz + py * sz + pz;
        if (idx < data.length) data[idx] = 5;
      }
    }

    // Pink canopy - wide and round, lower than regular trees
    const canopyCenterY = baseY + 12;
    for (let lx = tx - 10; lx <= tx + 10; lx++) {
      for (let ly = canopyCenterY - 4; ly <= canopyCenterY + 6; ly++) {
        for (let lz = tz - 10; lz <= tz + 10; lz++) {
          const dx = lx - tx;
          const dy = ly - canopyCenterY;
          const dz = lz - tz;
          const dist = Math.sqrt(dx * dx + dy * dy * 2.0 + dz * dz); // flattened ellipse
          if (dist <= 8) {
            const idx = lx * sy * sz + ly * sz + lz;
            if (idx < data.length && (data[idx] === 0 || data[idx] === 4)) {
              // Mix of pink blossom and some dark wood for branches inside
              const isEdge = dist > 6;
              const isBranch = (((x * 7 + z * 13 + y * 3) % 17) / 17) > 0.85;
              if (isBranch && !isEdge) {
                data[idx] = 5;
              } else {
                data[idx] = 12; // pink sakura
              }
            }
          }
        }
      }
    }

    // Fallen petals on ground around tree
    for (let gx = tx - 8; gx <= tx + 8; gx++) {
      for (let gz = tz - 8; gz <= tz + 8; gz++) {
        const gIdx = gx * sy * sz + (baseY - 1) * sz + gz;
        if (gIdx >= 0 && gIdx < data.length && data[gIdx] === 1) {
          if ((((gx * 11 + gz * 7) % 19) / 19) > 0.92) {
            data[gIdx] = 12; // pink on grass
          }
        }
      }
    }
  }

  buildPineTree(data: Uint8Array, sx: number, sy: number, sz: number, tx: number, baseY: number, tz: number) {
    if (baseY <= 0 || baseY >= sy - 20) return;
    // Tall straight trunk
    for (let h = 0; h < 18; h++) {
      const idx = tx * sy * sz + (baseY + h) * sz + tz;
      if (idx < data.length) data[idx] = 5;
    }
    // Tiered green canopy
    const tiers = [[16, 4], [13, 5], [10, 6], [7, 5]];
    for (const [h, r] of tiers) {
      const py = baseY + h;
      for (let lx = tx - r; lx <= tx + r; lx++) {
        for (let lz = tz - r; lz <= tz + r; lz++) {
          const d = Math.sqrt((lx - tx) * (lx - tx) + (lz - tz) * (lz - tz));
          if (d <= r) {
            const idx = lx * sy * sz + py * sz + lz;
            if (idx < data.length && (data[idx] === 0 || data[idx] === 4)) {
              data[idx] = 6; // leaves
            }
          }
        }
      }
    }
  }

  buildPond(data: Uint8Array, sx: number, sy: number, sz: number, cx: number, cz: number, rx: number, rz: number) {
    for (let x = cx - rx; x <= cx + rx; x++) {
      for (let z = cz - rz; z <= cz + rz; z++) {
        const dx = (x - cx) / rx;
        const dz = (z - cz) / rz;
        if (dx * dx + dz * dz <= 1.0) {
          // Dig down
          for (let y = 0; y < 30; y++) {
            const idx = x * sy * sz + y * sz + z;
            if (idx < data.length) {
              if (y < 18) {
                data[idx] = 4; // water
              } else if (y < 22) {
                data[idx] = 8; // sand bottom
              }
            }
          }
          // Lily pads / rocks on edges
          if (dx * dx + dz * dz > 0.7 && (((x * 7 + z * 13 + y * 3) % 17) / 17) > 0.85) {
            const surfaceIdx = x * sy * sz + 18 * sz + z;
            if (surfaceIdx < data.length) data[surfaceIdx] = 9; // stone
          }
        }
      }
    }
  }

  buildWheatField(data: Uint8Array, sx: number, sy: number, sz: number, fx: number, fz: number, fw: number, fl: number) {
    for (let x = fx; x < Math.min(sx, fx + fw); x++) {
      for (let z = fz; z < Math.min(sz, fz + fl); z++) {
        const gh = this.findGroundHeight(data, sx, sy, sz, x, z);
        if (gh > 0 && data[x * sy * sz + gh * sz + z] === 1) {
          // Replace grass with wheat at varying heights
          const height = 1 + Math.floor(Math.sin(x * 0.3) * Math.cos(z * 0.3) * 1.5 + 2);
          for (let h = 0; h < height; h++) {
            const idx = x * sy * sz + (gh + h) * sz + z;
            if (idx < data.length) data[idx] = 13; // golden wheat
          }
        }
      }
    }
  }

  buildStonePath(data: Uint8Array, sx: number, sy: number, sz: number, x1: number, z1: number, x2: number, z2: number) {
    const dx = x2 - x1;
    const dz = z2 - z1;
    const steps = Math.max(Math.abs(dx), Math.abs(dz)) * 2;

    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const wx = Math.floor(x1 + dx * t);
      const wz = Math.floor(z1 + dz * t);
      const gh = this.findGroundHeight(data, sx, sy, sz, wx, wz);

      // Path width 3
      for (let ox = -1; ox <= 1; ox++) {
        for (let oz = -1; oz <= 1; oz++) {
          const idx = (wx + ox) * sy * sz + gh * sz + (wz + oz);
          if (idx >= 0 && idx < data.length) {
            // Random stone pattern
            data[idx] = ((wx + ox + wz + oz) % 3 === 0) ? 9 : 3;
          }
        }
      }
    }
  }

  buildSteps(data: Uint8Array, sx: number, sy: number, sz: number, cx: number, baseY: number, cz: number, width: number, count: number) {
    for (let i = 0; i < count; i++) {
      const z = cz + i;
      const y = baseY + i;
      for (let x = cx - width; x <= cx + width; x++) {
        const idx = x * sy * sz + y * sz + z;
        if (idx < data.length) data[idx] = 9; // stone steps
      }
    }
  }

  buildFence(data: Uint8Array, sx: number, sy: number, sz: number, cx: number, baseY: number, cz: number, radius: number) {
    // Simple wooden fence posts around temple area
    const postInterval = 6;
    for (let angle = 0; angle < 360; angle += postInterval) {
      const rad = (angle * Math.PI) / 180;
      const px = Math.floor(cx + Math.cos(rad) * radius);
      const pz = Math.floor(cz + Math.sin(rad) * radius);
      // Post
      for (let y = baseY; y <= baseY + 4; y++) {
        const idx = px * sy * sz + y * sz + pz;
        if (idx < data.length) data[idx] = 5;
      }
    }
  }

  buildLantern(data: Uint8Array, sx: number, sy: number, sz: number, lx: number, baseY: number, lz: number) {
    // Stone base
    for (let y = baseY; y <= baseY + 1; y++) {
      for (let x = lx - 1; x <= lx + 1; x++) {
        for (let z = lz - 1; z <= lz + 1; z++) {
          const idx = x * sy * sz + y * sz + z;
          if (idx < data.length) data[idx] = 9;
        }
      }
    }
    // Pillar
    for (let y = baseY + 2; y <= baseY + 5; y++) {
      const idx = lx * sy * sz + y * sz + lz;
      if (idx < data.length) data[idx] = 9;
    }
    // Light box
    for (let x = lx - 1; x <= lx + 1; x++) {
      for (let z = lz - 1; z <= lz + 1; z++) {
        for (let y = baseY + 6; y <= baseY + 8; y++) {
          const idx = x * sy * sz + y * sz + z;
          if (idx < data.length) {
            data[idx] = (x === lx && z === lz) ? 15 : 9; // paper center, stone frame
          }
        }
      }
    }
    // Roof cap
    for (let x = lx - 2; x <= lx + 2; x++) {
      for (let z = lz - 2; z <= lz + 2; z++) {
        const idx = x * sy * sz + (baseY + 9) * sz + z;
        if (idx < data.length) data[idx] = 9;
      }
    }
  }

  findGroundHeight(data: Uint8Array, sx: number, sy: number, sz: number, x: number, z: number): number {
    for (let y = sy - 1; y >= 0; y--) {
      const idx = x * sy * sz + y * sz + z;
      if (data[idx] !== 0 && data[idx] !== 4) {
        return y;
      }
    }
    return 0;
  }
}

export function setupInput(canvas: HTMLCanvasElement) {
  window.addEventListener("keydown", (e: KeyboardEvent) => {
    keys[e.code] = true;
    if (e.code === "Escape") {
      mouseLocked = false;
      document.exitPointerLock();
    }
  });
  window.addEventListener("keyup", (e: KeyboardEvent) => {
    keys[e.code] = false;
  });

  canvas.addEventListener("click", () => {
    if (!mouseLocked) {
      canvas.requestPointerLock();
    }
  });

  document.addEventListener("pointerlockchange", () => {
    mouseLocked = document.pointerLockElement === canvas;
  });

  document.addEventListener("mousemove", (e: MouseEvent) => {
    if (!mouseLocked) return;
    camera.yaw += e.movementX * 0.002;
    camera.pitch -= e.movementY * 0.002;
    camera.pitch = Math.max(-Math.PI / 2 + 0.01, Math.min(Math.PI / 2 - 0.01, camera.pitch));
  });
}

export function updateCamera(deltaTime: number) {
  const speed = 8.0 * deltaTime;
  const forward: [number, number, number] = [
    Math.cos(camera.yaw) * Math.cos(camera.pitch),
    Math.sin(camera.pitch),
    Math.sin(camera.yaw) * Math.cos(camera.pitch),
  ];
  const right: [number, number, number] = [
    Math.cos(camera.yaw + Math.PI / 2),
    0,
    Math.sin(camera.yaw + Math.PI / 2),
  ];

  if (keys["KeyW"] || keys["ArrowUp"]) {
    camera.position[0] += forward[0] * speed;
    camera.position[1] += forward[1] * speed;
    camera.position[2] += forward[2] * speed;
  }
  if (keys["KeyS"] || keys["ArrowDown"]) {
    camera.position[0] -= forward[0] * speed;
    camera.position[1] -= forward[1] * speed;
    camera.position[2] -= forward[2] * speed;
  }
  if (keys["KeyA"] || keys["ArrowLeft"]) {
    camera.position[0] -= right[0] * speed;
    camera.position[2] -= right[2] * speed;
  }
  if (keys["KeyD"] || keys["ArrowRight"]) {
    camera.position[0] += right[0] * speed;
    camera.position[2] += right[2] * speed;
  }
  if (keys["Space"]) {
    camera.position[1] += speed;
  }
  if (keys["ShiftLeft"] || keys["ControlLeft"]) {
    camera.position[1] -= speed;
  }

  const worldSizeX = VOXEL_GRID_X * VOXEL_SCALE;
  const worldSizeY = VOXEL_GRID_Y * VOXEL_SCALE;
  const worldSizeZ = VOXEL_GRID_Z * VOXEL_SCALE;

  camera.position[0] = Math.max(0.1, Math.min(worldSizeX - 0.1, camera.position[0]));
  camera.position[1] = Math.max(0.1, Math.min(worldSizeY - 0.1, camera.position[1]));
  camera.position[2] = Math.max(0.1, Math.min(worldSizeZ - 0.1, camera.position[2]));
}
