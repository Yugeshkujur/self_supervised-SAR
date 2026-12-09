interface EmptyStateProps {
  kind: "missing" | "error" | "loading";
  title: string;
  message: string;
  command?: string;
  className?: string;
}

export function EmptyState({
  kind,
  title,
  message,
  command,
  className = "",
}: EmptyStateProps) {
  const errorClass = kind === "error" ? "empty-state--error" : "";
  const role = kind === "error" ? "alert" : "status";

  return (
    <div className={`empty-state ${errorClass} ${className}`.trim()} role={role}>
      <h3 className="empty-state-title">{title}</h3>
      <p>{message}</p>
      {command ? (
        <code className="empty-state-cmd">{`No data found: run ${command}`}</code>
      ) : null}
    </div>
  );
}
