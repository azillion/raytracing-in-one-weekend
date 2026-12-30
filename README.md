# Ray Tracing in One Weekend, in WebGPU

My WebGPU port of [Ray Tracing in One Weekend](https://raytracing.github.io/books/RayTracingInOneWeekend.html).

![A scene rendered by the WebGPU ray tracer](ray_traced.png)

The interesting bit of the port was translating the book's recursive ray tracing into a loop in a WGSL compute shader. Each bounce updates the ray and multiplies the color by the material's attenuation.

Start with [`rayColor`](src/main.ts#L414-L456), then follow a ray into the [sphere intersection](src/main.ts#L251-L303) and [material scattering](src/main.ts#L175-L215) functions. The shader source is embedded in the TypeScript file.

## Run locally

Use [Bun](https://bun.sh/) and a browser with WebGPU enabled.

```sh
bun install
bun run dev
```

Open the local URL printed by Vite.
