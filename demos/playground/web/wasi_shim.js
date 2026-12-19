// Zero-dependency browser + Node.js WASI Preview1 shim for godel_playground.wasm.
// Implements the exact 6 imports emitted by godelc/codegen/wasm32.gl:
//   fd_write, fd_read, proc_exit, args_sizes_get, args_get, clock_time_get

const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8");

class WasiExit extends Error {
  constructor(code) {
    super(`WASI proc_exit(${code})`);
    this.code = code;
  }
}

/**
 * Compile a godel_playground.wasm ArrayBuffer / Uint8Array once for reuse.
 * @param {BufferSource} bytes
 * @returns {Promise<WebAssembly.Module>}
 */
export async function compileGodelWasm(bytes) {
  if (!WebAssembly.validate(bytes)) {
    throw new Error("WebAssembly.validate rejected godel_playground.wasm");
  }
  return WebAssembly.compile(bytes);
}

/**
 * Run a compiled godel_playground.wasm module with the given CLI args and stdin string.
 * @param {WebAssembly.Module} module
 * @param {string[]} args - e.g. ["prove", "--json"]
 * @param {string} stdinText
 * @returns {Promise<{ exitCode: number, stdout: string, stderr: string, wallMs: number, json: any | null }>}
 */
export async function runGodelWasm(module, args = ["prove", "--json"], stdinText = "") {
  const argv = ["godel-playground", ...args];
  const argvBytes = argv.map((s) => encoder.encode(s + "\0"));
  const argvBufSize = argvBytes.reduce((acc, b) => acc + b.length, 0);

  const stdinBytes = encoder.encode(stdinText);
  let stdinPos = 0;

  const stdoutChunks = [];
  const stderrChunks = [];
  let memory = null;

  const getView = () => new DataView(memory.buffer);
  const getU8 = () => new Uint8Array(memory.buffer);

  const imports = {
    wasi_snapshot_preview1: {
      fd_write(fd, iovsPtr, iovsLen, nwrittenPtr) {
        const dv = getView();
        const mem = getU8();
        let total = 0;
        for (let i = 0; i < iovsLen; i++) {
          const base = iovsPtr + i * 8;
          const ptr = dv.getUint32(base, true);
          const len = dv.getUint32(base + 4, true);
          if (len > 0) {
            const copy = mem.slice(ptr, ptr + len);
            if (fd === 1) stdoutChunks.push(copy);
            else if (fd === 2) stderrChunks.push(copy);
            total += len;
          }
        }
        dv.setUint32(nwrittenPtr, total, true);
        return 0;
      },

      fd_read(fd, iovsPtr, iovsLen, nreadPtr) {
        const dv = getView();
        const mem = getU8();
        if (fd !== 0) {
          dv.setUint32(nreadPtr, 0, true);
          return 8; // EBADF
        }
        let total = 0;
        for (let i = 0; i < iovsLen; i++) {
          const base = iovsPtr + i * 8;
          const ptr = dv.getUint32(base, true);
          const len = dv.getUint32(base + 4, true);
          const avail = stdinBytes.length - stdinPos;
          if (avail <= 0) break;
          const n = Math.min(len, avail);
          mem.set(stdinBytes.subarray(stdinPos, stdinPos + n), ptr);
          stdinPos += n;
          total += n;
          if (n < len) break;
        }
        dv.setUint32(nreadPtr, total, true);
        return 0;
      },

      proc_exit(code) {
        throw new WasiExit(code >>> 0);
      },

      args_sizes_get(argcPtr, argvBufSizePtr) {
        const dv = getView();
        dv.setUint32(argcPtr, argv.length, true);
        dv.setUint32(argvBufSizePtr, argvBufSize, true);
        return 0;
      },

      args_get(argvPtr, argvBufPtr) {
        const dv = getView();
        const mem = getU8();
        let off = argvBufPtr;
        for (let i = 0; i < argvBytes.length; i++) {
          dv.setUint32(argvPtr + i * 4, off, true);
          mem.set(argvBytes[i], off);
          off += argvBytes[i].length;
        }
        return 0;
      },

      clock_time_get(clockId, _precision, timePtr) {
        const dv = getView();
        let ns;
        if (clockId === 1) {
          // CLOCK_MONOTONIC
          const ms = typeof performance !== "undefined" ? performance.now() : Date.now();
          ns = BigInt(Math.round(ms * 1e6));
        } else {
          // CLOCK_REALTIME
          ns = BigInt(Date.now()) * 1_000_000n;
        }
        dv.setBigUint64(timePtr, ns, true);
        return 0;
      },
    },
  };

  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const instance = await WebAssembly.instantiate(module, imports);
  memory = instance.exports.memory;

  let exitCode = 0;
  try {
    instance.exports._start();
  } catch (err) {
    if (err instanceof WasiExit) {
      exitCode = err.code;
    } else {
      throw err;
    }
  }
  const wallMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;

  const concat = (chunks) => {
    let len = 0;
    for (const c of chunks) len += c.length;
    const out = new Uint8Array(len);
    let p = 0;
    for (const c of chunks) {
      out.set(c, p);
      p += c.length;
    }
    return decoder.decode(out);
  };

  const stdout = concat(stdoutChunks);
  const stderr = concat(stderrChunks);

  let json = null;
  if (args.includes("--json") && stdout.trim().startsWith("{")) {
    try {
      json = JSON.parse(stdout);
    } catch {
      json = null;
    }
  }

  return { exitCode, stdout, stderr, wallMs, json };
}
