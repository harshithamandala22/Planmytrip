import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";

import { AppShell } from "@/components/layout/AppShell";
import { AlgorithmComparisonPage } from "@/pages/AlgorithmComparisonPage";
import { LandingPage } from "@/pages/LandingPage";
import { PlannerPage } from "@/pages/PlannerPage";

function App() {
  return (
    <BrowserRouter>
      <AppShell>
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route path="/planner" element={<PlannerPage />} />
          <Route path="/algorithms" element={<AlgorithmComparisonPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AppShell>
    </BrowserRouter>
  );
}

export default App;
