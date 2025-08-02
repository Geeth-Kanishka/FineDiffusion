import React from "react";
import ImageCanvas from "./ImageCanvas";
import ImageUploader from "./ImageUploader";
import useImageGenerator from "../hooks/useImageGenerator";
import { Button } from "flowbite-react";
import { FontAwesomeIcon } from "@fortawesome/react-fontawesome";
import { faDownload } from "@fortawesome/free-solid-svg-icons";
import { faEraser } from "@fortawesome/free-solid-svg-icons";
import { ToggleSwitch } from "flowbite-react";
import { Spinner } from "flowbite-react";

function ControlNetPage() {
  const {
    prompt2,
    setPrompt2,
    useUploadedImage,
    setUseUploadedImage,
    imageUrl2,
    loading,
    error,
    handleImageUpload,
    fetchImage,
    uploadedImage,
    canvasRef,
  } = useImageGenerator();

  const handleResetCanvas = () => {
    canvasRef.current.clearCanvas();
  };

  const handleDownload = () => {
    const link = document.createElement("a");
    link.href = imageUrl2;
    link.download = "generated_image.png";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="min-h-screen flex flex-col ">
      <div className="h-screen bg-[#ffffff] bg-[radial-gradient(#00000033_1px,#ffffff_1px)] bg-[size:20px_20px]">
        <div className="flex justify-center flex-row md:w-full ">
          <div className="flex flex-col items-center	 w-full">
            <h1 className="text-3xl font-bold mb-4 mt-3">Generate Image</h1>
            <input
              type="text"
              value={prompt2}
              onChange={(e) => setPrompt2(e.target.value)}
              placeholder="Enter your prompt"
              className="border border-gray-300 p-2 rounded mb-4 w-full max-w-md"
            />{" "}
            <div className="flex flex-row space-x-4">
              <ToggleSwitch
                className="pt-2"
                checked={useUploadedImage}
                label="Use image"
                onChange={() => setUseUploadedImage(!useUploadedImage)}
              />
              <ImageUploader
                handleImageUpload={handleImageUpload}
                uploadedImage={uploadedImage}
              />
            </div>
          </div>
        </div>
        <div className="flex justify-center flex-row md:w-4/4	">
          <div className="flex flex-col items-center">
            <div className="flex ">
              <div className="flex-1 mr-2">
                {useUploadedImage ? (
                  <img
                    src={uploadedImage}
                    alt=""
                    className="h-auto mb-4 border border-gray-300 rounded"
                    style={{ width: "500px", height: "500px" }}
                  />
                ) : (
                  <div className="relative">
                    <ImageCanvas ref={canvasRef} />
                    <Button
                      onClick={handleResetCanvas}
                      className="absolute bottom-2 right-2"
                      gradientDuoTone="greenToBlue"
                    >
                      <FontAwesomeIcon icon={faEraser} className="" />
                    </Button>
                  </div>
                )}
              </div>
              <div className="flex-1 ml-2">
                {loading ? (
                  <div
                    className="border border-gray-400 rounded bg-gray-300 flex items-center justify-center relative"
                    style={{ width: "500px", height: "500px" }}
                  >
                    <div className="flex flex-col items-center">
                      <Spinner aria-label="Loading spinner" className="mb-2" />
                      <span className="text-gray-500">Generating...</span>
                    </div>
                  </div>
                ) : imageUrl2 ? (
                  <div className="relative">
                    <img
                      src={imageUrl2}
                      alt="Generated"
                      className="h-auto border border-gray-300 rounded"
                      style={{ width: "500px", height: "500px" }}
                    />
                    <Button
                      onClick={handleDownload}
                      className="absolute bottom-2 right-2"
                      gradientDuoTone="greenToBlue"
                    >
                      <FontAwesomeIcon icon={faDownload} className="" />
                    </Button>
                  </div>
                ) : (
                  <div
                    className="border border-gray-400 rounded bg-gray-300 flex items-center justify-center"
                    style={{ width: "500px", height: "500px" }}
                  >
                    {error ? (
                      <span className="text-red-500">{error}</span>
                    ) : (
                      <span className="text-gray-500">No Image Generated</span>
                    )}
                  </div>
                )}
              </div>
            </div>
            <div className="flex items-center mb-4 mt-3"></div>
            <div className="flex flex-row">
              <Button
                onClick={fetchImage}
                disabled={loading}
                gradientDuoTone="purpleToBlue"
              >
                {loading ? "Generating..." : "Generate Image"}
              </Button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default ControlNetPage;
