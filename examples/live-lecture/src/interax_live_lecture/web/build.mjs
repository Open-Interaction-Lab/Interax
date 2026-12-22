import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { build } from "esbuild";

await mkdir("dist", { recursive: true });
const common = {
  bundle: true,
  nodePaths: [path.resolve("node_modules")],
  format: "esm",
  target: "es2022",
  minify: true,
  sourcemap: true,
  logLevel: "info",
};
await build({ ...common, entryPoints: ["src/main.ts"], outfile: "dist/main.js" });
// AudioWorklet modules load as separate scripts, so the player is its own bundle.
await build({
  ...common,
  entryPoints: ["../../../../../src/interax_voice/web/src/player-worklet.ts"],
  outfile: "dist/player-worklet.js",
});
await build({ ...common, entryPoints: ["style.css"], outfile: "dist/style.css" });
// The files keep their names from build to build, and a CDN or a browser may keep an old one for
// hours. The page asks for each by its content's hash, so a rebuilt file is fetched at once.
let page = await readFile("index.html", "utf8");
for (const [name, reference] of [["style.css", 'href="style.css"'], ["main.js", 'src="main.js"']]) {
  const hash = createHash("sha256").update(await readFile(`dist/${name}`)).digest("hex").slice(0, 10);
  page = page.replace(reference, reference.replace(name, `${name}?v=${hash}`));
}
await writeFile("dist/index.html", page);
