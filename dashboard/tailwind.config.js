/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        bg:      "#0d1117",
        panel:   "#161b22",
        border:  "#30363d",
        text:    "#e6edf3",
        sub:     "#8b949e",
        blue:    "#58a6ff",
        green:   "#3fb950",
        red:     "#f85149",
        yellow:  "#e3b341",
        purple:  "#bc8cff",
        engage:  "#f85149",
        neutral: "#e3b341",
        calm:    "#3fb950",
      },
      fontFamily: { mono: ["JetBrains Mono", "Fira Code", "monospace"] },
      animation: {
        "pulse-slow": "pulse 3s cubic-bezier(0.4,0,0.6,1) infinite",
        "fade-in":    "fadeIn 0.4s ease-out",
        "slide-up":   "slideUp 0.3s ease-out",
      },
      keyframes: {
        fadeIn:  { "0%": { opacity: 0 }, "100%": { opacity: 1 } },
        slideUp: { "0%": { opacity: 0, transform: "translateY(8px)" }, "100%": { opacity: 1, transform: "translateY(0)" } },
      },
    },
  },
  plugins: [],
};