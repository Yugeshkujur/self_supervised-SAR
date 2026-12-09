import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

function serveRepoResultsPlugin(): Plugin {
  const rootDir = path.dirname(fileURLToPath(import.meta.url));
  const resultsDir = path.resolve(rootDir, "../results");

  return {
    name: "serve-repo-results",
    configureServer(server) {
      server.middlewares.use("/data/results", (req, res, next) => {
        const cleanName = (req.url ?? "").replace(/^\/+/, "").split("?")[0] ?? "";
        if (!cleanName || cleanName.includes("..") || !cleanName.endsWith(".json")) {
          next();
          return;
        }
        const filePath = path.join(resultsDir, cleanName);
        if (!existsSync(filePath)) {
          res.statusCode = 404;
          res.setHeader("Content-Type", "application/json");
          res.end(JSON.stringify({ error: `Missing results file: ${cleanName}` }));
          return;
        }
        res.statusCode = 200;
        res.setHeader("Content-Type", "application/json; charset=utf-8");
        res.end(readFileSync(filePath, "utf-8"));
      });
    },
    writeBundle(options) {
      const outDir = options.dir ? path.resolve(options.dir) : path.resolve(rootDir, "dist");
      const targetDir = path.join(outDir, "data", "results");
      if (!existsSync(resultsDir)) return;
      mkdirSync(targetDir, { recursive: true });
      for (const file of readdirSync(resultsDir)) {
        if (file.endsWith(".json")) {
          copyFileSync(path.join(resultsDir, file), path.join(targetDir, file));
        }
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), serveRepoResultsPlugin()],
  server: {
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: "./src/setupTests.ts",
  },
});
