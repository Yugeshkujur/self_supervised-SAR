import type { ReactNode } from "react";

interface BadgeProps {
  children: ReactNode;
  variant?: "default" | "accent" | "burgundy";
  className?: string;
}

export function Badge({
  children,
  variant = "default",
  className = "",
}: BadgeProps) {
  const variantClass = variant === "default" ? "" : `badge--${variant}`;
  return <span className={`badge ${variantClass} ${className}`.trim()}>{children}</span>;
}
