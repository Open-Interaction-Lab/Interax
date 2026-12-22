import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { build } from "esbuild";

await mkdir("dist", { recursive: true });
const common = {
  bundle: true,
  format: "esm",
  target: "es2022",
  minify: true,
  sourcemap: true,
  logLevel: "info",
};
// AudioWorklet modules load as separate scripts, so the player is its own bundle.
await Promise.all([
  build({ ...common, entryPoints: ["src/main.ts"], outfile: "dist/main.js" }),
  build({ ...common, entryPoints: ["src/player-worklet.ts"], outfile: "dist/player-worklet.js" }),
  build({ ...common, entryPoints: ["style.css"], outfile: "dist/style.css" }),
  build({ ...common, format: "iife", entryPoints: ["src/preview.ts"], outfile: "dist/preview.js" }),
]);

const assets = await Promise.all(["style.css", "main.js"].map(async (name) => {
  const contents = await readFile(`dist/${name}`);
  const hash = createHash("sha256").update(contents).digest("hex").slice(0, 10);
  return [name, hash];
}));
let html = await readFile("index.html", "utf8");
for (const [name, hash] of assets) {
  html = html.replace(`"${name}"`, `"${name}?v=${hash}"`);
}
await writeFile("dist/index.html", html);
