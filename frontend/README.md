# Sign Language Translator Frontend

A modern React + Three.js frontend for the Sign Language Translation application with a charcoal theme and smooth animations.

## Features

- 🎥 **Drag & Drop Video Upload** - Easy video file uploading
- 🎨 **Dark Charcoal Theme** - Professional dark interface
- 💫 **3D Animations** - Smooth Three.js powered visualizations
- 📱 **Responsive Design** - Works on desktop and tablet
- ⚡ **Fast Development** - Vite-powered hot module reloading
- 🔄 **Real-time Processing** - Live translation results

## Tech Stack

- **React 18** - Modern UI framework
- **Three.js** - 3D graphics library
- **Vite** - Next generation build tool
- **Axios** - HTTP client for API calls
- **CSS3** - Custom properties with charcoal theme

## Setup

```bash
npm install
npm run dev
```

Frontend will run on `http://localhost:3000`

## Building

```bash
npm run build
```

Generates optimized production build in `dist/` folder.

## Project Structure

```
src/
├── App.jsx                  # Main app component
├── main.jsx                 # Entry point
├── components/
│   ├── VideoUploader.jsx    # Video upload component
│   ├── TranslationResult.jsx # Result display
│   └── AnimationCanvas.jsx  # Three.js canvas
└── styles/
    └── index.css            # Charcoal theme styles
```

## Key Components

### VideoUploader
- Drag and drop support
- Video preview
- File validation
- Loading states

### AnimationCanvas
- Three.js scene setup
- Animated geometric shapes
- Floating objects
- Responsive rendering

### TranslationResult
- Display translated text
- Error handling
- Loading indicators
- Success messages

## Styling

All styling uses CSS custom properties with a charcoal theme:

```css
--bg-primary: #1a1a1a        /* Main background */
--bg-secondary: #2d2d2d      /* Secondary background */
--text-primary: #e0e0e0      /* Primary text */
--accent: #4a9eff            /* Accent color (cyan) */
--success: #4ade80            /* Success color (green) */
--error: #ff6b6b              /* Error color (red) */
```

Font: `ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas`

## API Integration

The frontend connects to the backend API at `http://localhost:8000`

### Endpoints Used

- `POST /api/translate` - Submit video for translation
- `GET /api/models` - Get model information

## Environment Variables

No required environment variables. Optional:

```
VITE_API_URL=http://localhost:8000  # Backend API url
```

## Development

### Hot Module Reloading
Changes to React components are reflected instantly without full page reload.

### Browser DevTools
React DevTools and Three.js DevTools can be used for debugging.

### Performance
- Memoized components prevent unnecessary re-renders
- Three.js canvas with requestAnimationFrame for smooth 60 FPS
- Lazy loading of components

## Deployment

### Production Build
```bash
npm run build
```

### Docker
```bash
docker build -t slt-frontend .
docker run -p 3000:3000 slt-frontend
```

### Static Hosting
The built `dist/` folder can be served by any static hosting service:
- Vercel
- Netlify
- GitHub Pages
- AWS S3
- Any CDN

## Troubleshooting

### Port 3000 in use
```bash
VITE_PORT=3001 npm run dev
```

### Canvas not rendering
- Check browser console for WebGL errors
- Ensure Three.js is properly installed
- Check GPU support

### API calls failing
- Verify backend is running on port 8000
- Check browser console for CORS errors
- Verify `vite.config.js` proxy configuration

## Browser Support

- Chrome 90+
- Firefox 88+
- Safari 14+
- Edge 90+

## Performance Tips

- Use browser DevTools Network tab to monitor API calls
- Monitor DevTools Performance tab for animation smoothness
- Clear browser cache if styles aren't updating: Ctrl+Shift+Delete

## Contributing

1. Create a new branch for features
2. Keep components small and focused
3. Follow the existing code style
4. Test in multiple browsers
5. Update documentation

## License

Proprietary - All rights reserved
