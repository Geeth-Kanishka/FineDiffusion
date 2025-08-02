import React from "react";

const SettingsModal = ({
  isOpen,
  toggleSettings,
  withoutControlnet,
  setWithoutControlnet,
}) => {
  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 bg-black bg-opacity-50 flex justify-center items-center">
      <div className="bg-white p-6 rounded shadow-lg flex flex-col items-center	">
        <h2 className="text-2xl font-bold mb-4">Settings</h2>
        <label className="block mb-2">
          <input
            type="checkbox"
            checked={withoutControlnet}
            onChange={() => setWithoutControlnet(!withoutControlnet)}
            className="mr-2"
          />
          Disable ControlNet
        </label>
        <button
          onClick={toggleSettings}
          className="mt-4 px-4 py-2 bg-blue-600 text-white rounded"
        >
          Close
        </button>
      </div>
    </div>
  );
};

export default SettingsModal;
