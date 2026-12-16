"use client";

import { useEffect, useRef } from "react";

type NodePoint = {
  x: number;
  y: number;
  z: number;
  active: boolean;
};

// 3D lattice of transformer tensor coordinates (6 x 4 x 4 grid)
const GRID_POINTS: NodePoint[] = [];
for (let ix = -2.5; ix <= 2.5; ix += 1) {
  for (let iy = -1.5; iy <= 1.5; iy += 1) {
    for (let iz = -1.5; iz <= 1.5; iz += 1) {
      const idx = GRID_POINTS.length;
      GRID_POINTS.push({
        x: ix * 1.15,
        y: iy * 0.95,
        z: iz * 1.05,
        active: idx % 13 === 0 || idx % 19 === 0,
      });
    }
  }
}

export default function TensorField3D() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    let rafId = 0;
    let visible = true;
    let angle = 0;
    let pointerX = 0;
    let pointerY = 0;
    let targetX = 0;
    let targetY = 0;
    let lastTime = performance.now();

    const onPointerMove = (e: PointerEvent) => {
      const nx = e.clientX / window.innerWidth - 0.5;
      const ny = e.clientY / window.innerHeight - 0.5;
      targetX = nx * 0.35;
      targetY = ny * 0.25;
    };

    const draw = (now: number) => {
      const dt = Math.min(now - lastTime, 40);
      lastTime = now;

      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (!w || !h) {
        if (visible && !reduceMotion.matches) rafId = requestAnimationFrame(draw);
        return;
      }

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      if (!reduceMotion.matches) {
        angle += dt * 0.00018;
        pointerX += (targetX - pointerX) * 0.06;
        pointerY += (targetY - pointerY) * 0.06;
      }

      const rotY = angle + pointerX;
      const rotX = 0.28 + pointerY;
      const cosY = Math.cos(rotY);
      const sinY = Math.sin(rotY);
      const cosX = Math.cos(rotX);
      const sinX = Math.sin(rotX);

      const fov = Math.min(w, h) * 0.92;
      const cx = w / 2;
      const cy = h * 0.38;

      const projected = GRID_POINTS.map((p) => {
        const x1 = p.x * cosY - p.z * sinY;
        const z1 = p.x * sinY + p.z * cosY;
        const y2 = p.y * cosX - z1 * sinX;
        const z2 = p.y * sinX + z1 * cosX;

        const depth = z2 + 6.2;
        const scale = fov / Math.max(depth, 1.2);
        return {
          sx: cx + x1 * scale,
          sy: cy + y2 * scale,
          z: z2,
          scale,
          active: p.active,
        };
      }).sort((a, b) => a.z - b.z);

      // Subtle wireframe lattice edges between close neighbor nodes
      ctx.lineWidth = 0.7;
      for (let i = 0; i < projected.length; i++) {
        const a = projected[i];
        if (a.z < -2.2) continue;
        for (let j = i + 1; j < projected.length; j++) {
          const b = projected[j];
          const dx = a.sx - b.sx;
          const dy = a.sy - b.sy;
          const distSq = dx * dx + dy * dy;
          if (distSq < 8800 && (a.active || b.active)) {
            ctx.strokeStyle = "rgba(240, 54, 3, 0.09)";
            ctx.beginPath();
            ctx.moveTo(a.sx, a.sy);
            ctx.lineTo(b.sx, b.sy);
            ctx.stroke();
          } else if (distSq < 6200) {
            ctx.strokeStyle = "rgba(255, 255, 255, 0.035)";
            ctx.beginPath();
            ctx.moveTo(a.sx, a.sy);
            ctx.lineTo(b.sx, b.sy);
            ctx.stroke();
          }
        }
      }

      for (const pt of projected) {
        const normDepth = Math.max(0.15, Math.min(1, (pt.z + 2.5) / 5));
        const radius = pt.active ? 2.2 * normDepth + 0.6 : 1.35 * normDepth + 0.3;
        ctx.beginPath();
        ctx.arc(pt.sx, pt.sy, radius, 0, Math.PI * 2);
        ctx.fillStyle = pt.active
          ? `rgba(240, 54, 3, ${0.22 + normDepth * 0.55})`
          : `rgba(245, 242, 240, ${0.06 + normDepth * 0.16})`;
        ctx.fill();
      }

      if (visible && !reduceMotion.matches) {
        rafId = requestAnimationFrame(draw);
      }
    };

    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      cancelAnimationFrame(rafId);
      if (visible) {
        lastTime = performance.now();
        rafId = requestAnimationFrame(draw);
      }
    });

    window.addEventListener("pointermove", onPointerMove, { passive: true });
    observer.observe(canvas);
    rafId = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(rafId);
      observer.disconnect();
      window.removeEventListener("pointermove", onPointerMove);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 h-full w-full opacity-90 [mask-image:radial-gradient(ellipse_78%_70%_at_50%_40%,black_25%,transparent_85%)]"
    />
  );
}
