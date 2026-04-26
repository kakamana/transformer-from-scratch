import "./globals.css";

export const metadata = {
  title: "Transformer from Scratch",
  description: "Attention Is All You Need — interactive attention heatmap demo.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
