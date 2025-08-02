import React from "react";
import { BrowserRouter as Router, Route, Routes } from "react-router-dom";
import Navbar from "./components/Navbar";
import ControlNetPage from "./components/ControlNetPage";
import SubjectPersonalizationPage from "./components/SubjectPersonalizationPage";
import About from "./components/About";

function App() {
  return (
    <Router>
      <div className="min-h-screen flex flex-col ">
        <Navbar />
        <Routes>
          <Route path="/" element={<ControlNetPage />} />
          <Route
            path="/subject-personalization"
            element={<SubjectPersonalizationPage />}
          />
          <Route path="/about" element={<About />} />
        </Routes>
      </div>
    </Router>
  );
}

export default App;
