import { useId } from "react";
const colors: Record<string, string[]> = {
  qwen: ["#8574ed", "#ffccbf", "#aa89df", "#7755c1", "#423283", "#211b59"],
  wai: ["#fb829a", "#ffe8b7", "#fc9d83", "#db5b75", "#8e395b", "#49234a"],
  wai_dmd2: ["#df6789", "#ffd9a8", "#ea8a74", "#b84463", "#772b4d", "#3d1b3e"],
  janku: ["#4c9fbe", "#f5ffd2", "#8cdacb", "#3999a3", "#216680", "#123649"],
  janku_dmd2: ["#3b89ab", "#e6f5c9", "#74c5bd", "#2d7f8d", "#1b556e", "#102c3d"],
  zimage: ["#c86d42", "#ffe7b3", "#d48a5b", "#964d4e", "#532c44", "#26172d"],
  dmd2: ["#7d66c2", "#f9cf9f", "#9e7fd1", "#6856a5", "#443678", "#231c47"],
  empty: ["#b8a5ff", "#ffe0d9", "#c9aff7", "#a485ef", "#8060d7", "#563aa9"],
};
function pickPalette(name: string): string[] {
  if (colors[name]) return colors[name];
  const low = name.toLowerCase();
  if (low.includes("wai") || low.includes("illustrious"))
    return ["#f26d99", "#ffe0c2", "#f08898", "#c94874", "#7b2c54", "#3d193d"];
  if (low.includes("qwen")) return colors.qwen;
  if (low.includes("zimage") || low.includes("z_image")) return colors.zimage;
  return colors.empty;
}
export function Art({ name }: { name: string }) {
  const id = useId();
  const [sky, haze, far, mid, near, trees] = pickPalette(name);
  return (
    <svg
      viewBox="0 0 180 130"
      preserveAspectRatio="xMidYMid slice"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={id} x2="0" y2="1">
          <stop stopColor={sky} />
          <stop offset=".65" stopColor={haze} />
        </linearGradient>
      </defs>
      <rect width="180" height="130" fill={"url(#" + id + ")"} />
      <circle cx={name === "wai" ? 72 : 112} cy="49" r="20" fill="#fff8e4" />
      <path
        fill="white"
        opacity=".65"
        d="M5 38q6-6 14-4q8-15 18-3q10-2 14 7M124 26q6-5 11-4q9-14 17 0q11-1 16 4"
      />
      <path fill={far} d="M0 86L36 42L66 74L90 53L121 78L157 45L180 68V130H0" />
      <path fill={mid} d="M0 51L30 67L51 59L89 85L145 62L180 83V130H0" />
      <path fill={near} d="M0 71 Q27 68 89 98 Q129 77 180 69 V130H0" />
      <path fill={trees} d="M0 90 Q65 108 108 108L180 88V130H0" />
      {Array.from({ length: 34 }, (_, i) => {
        const x = i * 5.5,
          d = Math.abs(90 - x) / 90,
          h = (13 + Math.sin(i * 17) * 8) * d * 3;
        return (
          <path
            key={i}
            transform={
              "translate(" +
              x +
              " " +
              (115 - d * 18) +
              ") scale(" +
              h / 40 +
              ")"
            }
            fill={trees}
            d="M0-40L-5-25H-3L-8-14H-5L-10 1H10L5-14H8L3-25H5Z"
          />
        );
      })}
      <path
        d="M58 31q4 0 6 4q1-4 6-5M75 23q3 0 5 3q2-4 5-4"
        fill="none"
        stroke={near}
        strokeWidth="1.7"
        strokeLinecap="round"
      />
    </svg>
  );
}
