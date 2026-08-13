export interface DependencyStatus {
  database: "ok" | "unavailable";
  cache: "ok" | "unavailable";
}

export interface HealthResponse {
  status: "ok" | "degraded";
  app_name: string;
  environment: string;
  demo_mode: boolean;
  dependencies: DependencyStatus;
}
