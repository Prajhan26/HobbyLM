import type { NextConfig } from "next";

// Unwrapped (the Dan Koe Odyssey page) runs on our Oracle server; Vercel forwards this path to it,
// so visitors stay on fuellabs.in. The server address is only used behind the scenes.
const ODYSSEY = "https://fuellabs-tools.duckdns.org/odyssey";

const nextConfig: NextConfig = {
  poweredByHeader: false,
  async rewrites() {
    return [
      { source: "/hobbyembed/dankoe-odyssey", destination: `${ODYSSEY}/` },
      { source: "/hobbyembed/dankoe-odyssey/:path*", destination: `${ODYSSEY}/:path*` },
    ];
  },
};

export default nextConfig;
