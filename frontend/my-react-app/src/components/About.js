import React from "react";

const About = () => {
  return (
    <div className="-z-10 pt-20 pl-8 absolute inset-0 h-full w-full bg-white [background:radial-gradient(125%_125%_at_50%_10%,#fff_40%,#130659_100%)]">
      <h1 className="text-3xl font-bold ">About This App</h1>
      <p className="mt-5 ">
        This application allows users to generate images based on prompts. You
        can also draw on a canvas or upload an image to start a customized
        generation process.
      </p>
    </div>
  );
};

export default About;
