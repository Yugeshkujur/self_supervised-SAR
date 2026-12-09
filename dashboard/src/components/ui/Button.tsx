import type { ButtonHTMLAttributes, ReactNode } from "react";

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  children: ReactNode;
  variant?: "secondary" | "primary";
}

export function Button({
  children,
  variant = "secondary",
  className = "",
  type = "button",
  ...rest
}: ButtonProps) {
  const variantClass = variant === "primary" ? "btn--primary" : "";
  return (
    <button
      type={type}
      className={`btn ${variantClass} ${className}`.trim()}
      {...rest}
    >
      {children}
    </button>
  );
}
