import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // The API runs on :8000; proxying keeps the frontend on one origin.
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
