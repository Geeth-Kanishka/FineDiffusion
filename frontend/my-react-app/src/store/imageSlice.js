import { createSlice } from "@reduxjs/toolkit";

const imageSlice = createSlice({
  name: "image",
  initialState: {
    prompt2: "",
    prompt: "",
    imageUrl: "",
    imageUrl2: "",
    loading: false,
    error: "",
    error2: "",
    uploadedImage: null,
    withoutControlnet: false,
  },
  reducers: {
    setPrompt: (state, action) => {
      state.prompt = action.payload;
    },
    setPrompt2: (state, action) => {
      state.prompt2 = action.payload;
    },
    setImageUrl: (state, action) => {
      state.imageUrl = action.payload;
    },
    setImageUrl2: (state, action) => {
      state.imageUrl2 = action.payload;
    },
    setLoading: (state, action) => {
      state.loading = action.payload;
    },
    setError: (state, action) => {
      state.error = action.payload;
    },
    setError2: (state, action) => {
      state.error2 = action.payload;
    },
    setUploadedImage: (state, action) => {
      state.uploadedImage = action.payload;
    },
    setWithoutControlnet: (state, action) => {
      state.withoutControlnet = action.payload;
    },
  },
});

export const {
  setPrompt,
  setPrompt2,
  setImageUrl,
  setImageUrl2,
  setLoading,
  setError,
  setError2,
  setUploadedImage,
  setWithoutControlnet,
} = imageSlice.actions;

export const selectImageState = (state) => state.image;

export default imageSlice.reducer;
