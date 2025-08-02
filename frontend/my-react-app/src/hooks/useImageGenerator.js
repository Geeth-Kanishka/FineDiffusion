import { useState, useRef } from "react";
import { useSelector, useDispatch } from "react-redux";
import {
  setPrompt2,
  setPrompt,
  setImageUrl,
  setLoading,
  setError,
  setUploadedImage,
  setError2,
  setWithoutControlnet,
  selectImageState,
  setImageUrl2,
} from "../store/imageSlice";

const useImageGenerator = () => {
  const dispatch = useDispatch();
  const [useUploadedImage, setUseUploadedImage] = useState(false);
  const {
    prompt,
    prompt2,
    imageUrl,
    imageUrl2,
    loading,
    error,
    error2,
    uploadedImage,
    withoutControlnet,
  } = useSelector(selectImageState);
  const canvasRef = useRef(null);

  const handleImageUpload = (e) => {
    const file = e.target.files[0];
    if (file) {
      const reader = new FileReader();
      reader.onloadend = () => {
        dispatch(setUploadedImage(reader.result));
      };
      reader.readAsDataURL(file);
    }
  };

  const fetchImage = async () => {
    if (!prompt2) {
      dispatch(setError("Please enter a prompt."));
      return;
    }

    dispatch(setLoading(true));
    dispatch(setError(""));

    try {
      let dataURL = uploadedImage;
      let isDrawnImage = false;
      console.log("useUploadedImage:::", useUploadedImage);
      if (!useUploadedImage) {
        dataURL = await canvasRef.current.exportImage("png");
        isDrawnImage = true;
      }

      const base64Image = dataURL.split(",")[1];
      console.log(prompt2);
      const response = await fetch("http://localhost:5000/generate-image", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          prompt: prompt2,
          image: base64Image,
          is_drawn_image: isDrawnImage,
          negative_prompt: "",
          withoutControlnet: false,
        }),
      });

      if (!response.ok) {
        throw new Error("Network response was not ok");
      }

      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      dispatch(setImageUrl2(url));
    } catch (error) {
      dispatch(setError("Error fetching image: " + error.message));
    } finally {
      dispatch(setLoading(false));
    }
  };

  const fetchImageSubject = async () => {
    if (!prompt) {
      dispatch(setError2("Please enter a prompt."));
      return;
    }

    dispatch(setLoading(true));
    dispatch(setError2(""));

    try {
      let isDrawnImage = false;
      console.log("useUploadedImage:::", useUploadedImage);

      const base64Image = "";

      const response = await fetch("http://localhost:5000/generate-image", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          prompt: prompt,
          image: base64Image,
          is_drawn_image: isDrawnImage,
          negative_prompt: "",
          withoutControlnet: true,
        }),
      });

      if (!response.ok) {
        throw new Error("Network response was not ok");
      }

      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      dispatch(setImageUrl(url));
    } catch (error) {
      dispatch(setError2("Error fetching image: " + error.message));
    } finally {
      dispatch(setLoading(false));
    }
  };

  return {
    prompt,
    setPrompt: (value) => dispatch(setPrompt(value)),
    setPrompt2: (value) => dispatch(setPrompt2(value)),
    imageUrl,
    imageUrl2,
    setUseUploadedImage,
    useUploadedImage,
    loading,
    error,
    uploadedImage,
    error2,
    handleImageUpload,
    withoutControlnet,
    setWithoutControlnet: (value) => dispatch(setWithoutControlnet(value)),
    fetchImage,
    fetchImageSubject,
    canvasRef,
    prompt2,
  };
};

export default useImageGenerator;
