import React, { forwardRef, useImperativeHandle, useRef } from "react";
import { ReactSketchCanvas } from "react-sketch-canvas";

const ImageCanvas = forwardRef((_, ref) => {
  const canvasRef = useRef();

  useImperativeHandle(ref, () => ({
    clearCanvas: () => {
      canvasRef.current.clearCanvas();
    },
    exportImage: () => {
      return canvasRef.current.exportImage("png");
    },
  }));

  return (
    <div className="border border-gray-300 mb-4">
      <ReactSketchCanvas
        ref={canvasRef}
        style={{
          border: "1px solid #000",
          maxWidth: "500px",
          maxHeight: "500px",
        }}
        strokeWidth={1}
        strokeColor="#000"
        width="1024px"
        height="1024px"
      />
    </div>
  );
});

export default ImageCanvas;
