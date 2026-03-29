import React, { useState } from 'react'
import VideoUploader from './components/VideoUploader'
import AnimationCanvas from './components/AnimationCanvas'
import axios from 'axios'

const App = () => {
    const [selectedFile, setSelectedFile] = useState(null)
    const [isLoading, setIsLoading] = useState(false)
    const [result, setResult] = useState(null)
    const [error, setError] = useState(null)

    const handleFileSelect = (file) => {
        setSelectedFile(file)
        setError(null)
        setResult(null)
    }

    const handleTranslate = async () => {
        if (!selectedFile) {
            setError('Select a video first')
            return
        }

        setIsLoading(true)
        setError(null)
        setResult(null)

        const formData = new FormData()
        formData.append('file', selectedFile)

        try {
            const response = await axios.post('/api/translate', formData, {
                headers: { 'Content-Type': 'multipart/form-data' }
            })

            if (response.data.status === 'success') {
                setResult(response.data.translation)
            } else {
                setError('Translation failed.')
            }
        } catch (err) {
            setError(err.response?.data?.detail || err.message || 'Error processing video')
        } finally {
            setIsLoading(false)
        }
    }

    return (
        <>
            <div className="overlay"></div>
            <AnimationCanvas />

            <div className="app-shell">
                <h1 className="main-title">Sign Language Translation</h1>
                
                <div className="panel">
                    <p className="subtitle">Choose the video you want to translate:</p>

                    <VideoUploader onFileSelect={handleFileSelect} />

                    {selectedFile && (
                        <div className="file-info">
                            📂 {selectedFile.name} • {(selectedFile.size / (1024 * 1024)).toFixed(1)}MB
                        </div>
                    )}

                    <button
                        onClick={handleTranslate}
                        disabled={!selectedFile || isLoading}
                    >
                        {isLoading ? (
                            <>
                                <span className="loading-spinner"></span>
                                Translating...
                            </>
                        ) : (
                            'Translate'
                        )}
                    </button>

                    {error && (
                        <div className="error-message">
                            ✗ {error}
                        </div>
                    )}

                    {result && (
                        <div className="result-box">
                            <div className="result-text">"{result}"</div>
                        </div>
                    )}
                </div>
            </div>
        </>
    )
}

export default App
