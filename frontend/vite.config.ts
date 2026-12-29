import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `pnpm run dev` serves the UI on :5173 and sends /api to the server (LOCAL_ASR_BACKEND, default :8000).
export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: { outDir: "dist", emptyOutDir: true },
  server: {
    host: "0.0.0.0",
    proxy: { "/api": process.env.LOCAL_ASR_BACKEND ?? "http://127.0.0.1:8000" },
  },
});
