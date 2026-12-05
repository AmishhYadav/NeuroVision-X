import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  base: "/",
  build: {
    outDir: "dist",
    // vendor-three alone is ~740 kB (three.js is one big module graph that
    // cannot be split smaller). 800 keeps the warning meaningful: it fires
    // again if three grows or any app chunk gets heavy.
    chunkSizeWarningLimit: 800,
    rolldownOptions: {
      output: {
        // three.js is most of the ~880 kB chunk the build used to warn about,
        // and no split makes it smaller. Pulling it (and the R3F glue) into
        // their own named vendor chunks means an edit to app code never busts
        // the cached three.js, and the pages that never draw 3D (the clinical
        // upload view, the empty /app) do not fetch either one at all.
        codeSplitting: {
          groups: [
            // Named explicitly so React and its scheduler stay in the entry's
            // own dependency, instead of landing in the R3F chunk below.
            { name: "vendor-react", test: /node_modules[\\/](react|react-dom|scheduler|use-sync-external-store)[\\/]/, priority: 30 },
            { name: "vendor-three", test: /node_modules[\\/](three|three-stdlib|meshline|camera-controls|stats-gl|maath)[\\/]/, priority: 20 },
            { name: "vendor-r3f", test: /node_modules[\\/](@react-three|react-reconciler|its-fine|zustand|suspend-react)[\\/]/, priority: 10 },
          ],
        },
      },
    },
  },
  server: {
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
