/** @type {import('next').NextConfig} */
const nextConfig = {
  webpack: (config) => {
    // Required for @xenova/transformers ONNX runtime web in Next.js
    config.resolve.alias = {
      ...config.resolve.alias,
      "sharp$": false,
      "onnxruntime-node$": false,
    };
    return config;
  },
};

export default nextConfig;

