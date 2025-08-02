import React from "react";
import { Button, Popover } from "flowbite-react";

const SubjectSelector = ({
  handleImageSelect,
  selectedImage,
  isSettingsOpen,
  setIsSettingsOpen,
}) => {
  console.log("Selected Image: ", selectedImage);
  return (
    <Popover
      aria-labelledby="default-popover"
      content={
        <div className="flex space-x-4 mb-4 p-4">
          <img
            src="/dogimage.jpg"
            alt="Placeholder 1"
            className={`cursor-pointer border rounded w-36 h-36 ${
              selectedImage === "image1" ? "border-blue-500" : "border-gray-300"
            }`}
            onClick={() => handleImageSelect("image1")}
          />
          <img
            src="/sub2.png"
            alt="Placeholder 2"
            className={`cursor-pointer border rounded w-36 h-36 ${
              selectedImage === "image2" ? "border-blue-500" : "border-gray-300"
            }`}
            onClick={() => handleImageSelect("image2")}
          />
        </div>
      }
      open={isSettingsOpen}
      onOpenChange={setIsSettingsOpen}
    >
      <Button className="w-36">Subject Selector</Button>
    </Popover>
  );
};

export default SubjectSelector;
