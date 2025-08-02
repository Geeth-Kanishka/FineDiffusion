import React from "react";
import { FileInput } from "flowbite-react";

const ImageUploader = ({ handleImageUpload, uploadedImage }) => {
  return (
    <div className="mb-4">
      <FileInput
        onChange={handleImageUpload}
        accept="image/*"
        type="file"
        id="file-upload"
      />
    </div>
  );
};

export default ImageUploader;
