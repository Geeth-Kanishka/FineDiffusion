import React, { useState } from "react";
import useImageGenerator from "../hooks/useImageGenerator";
import SubjectSelector from "./SubjectSelector";
import { Button } from "flowbite-react";
import { Spinner } from "flowbite-react";

function SubjectPersonalizationPage() {
  const [selectedImage, setSelectedImage] = useState(null);
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);

  const { prompt, setPrompt, imageUrl, loading, error2, fetchImageSubject } =
    useImageGenerator();

  const handleImageSelect = (image) => {
    if (image === "image1") {
      setPrompt("g_geeth_k dog, ");
    } else if (image === "image2") {
      setPrompt("k_kanishka_m person, ");
    }
    setSelectedImage(image);
    setIsSettingsOpen(false);
  };

  return (
    <div className="min-h-screen flex flex-col ">
      <div className="h-screen bg-[#ffffff] bg-[radial-gradient(#00000033_1px,#ffffff_1px)] bg-[size:20px_20px]">
        <div className="flex justify-center flex-row md:w-full ">
          <div className="flex flex-col items-center	 w-full">
            <h1 className="text-3xl font-bold mb-4 mt-3">Generate Image</h1>
            <input
              type="text"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Enter your prompt"
              className="border border-gray-300 p-2 rounded mb-4 w-full max-w-md"
            />{" "}
          </div>
        </div>
        <div className="flex justify-center flex-row md:w-4/4	">
          <div className="flex flex-col items-center">
            <div className="flex ">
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
                ) : imageUrl ? (
                  <img
                    src={imageUrl}
                    alt="Generated"
                    className="h-auto border border-gray-300 rounded"
                    style={{ width: "500px", height: "500px" }}
                  />
                ) : (
                  <div
                    className="border border-gray-400 rounded bg-gray-300 flex items-center justify-center"
                    style={{ width: "500px", height: "500px" }}
                  >
                    {error2 ? (
                      <span className="text-red-500">{error2}</span>
                    ) : (
                      <span className="text-gray-500">No Image Generated</span>
                    )}
                  </div>
                )}
              </div>
            </div>

            <div className="flex flex-row gap-4 mt-5">
              <SubjectSelector
                handleImageSelect={handleImageSelect}
                selectedImage={selectedImage}
                isSettingsOpen={isSettingsOpen}
                setIsSettingsOpen={setIsSettingsOpen}
              />
            </div>

            <div className="flex items-center mb-4 mt-3"></div>
            <div className="flex flex-row">
              <Button
                onClick={fetchImageSubject}
                disabled={loading}
                withoutControlnet={true}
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

export default SubjectPersonalizationPage;
