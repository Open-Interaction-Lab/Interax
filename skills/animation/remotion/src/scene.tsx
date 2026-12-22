import {AbsoluteFill, interpolate, useCurrentFrame, useVideoConfig} from 'remotion';

export const InteraxScene = ({scene}: {scene: string}) => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const opacity = interpolate(frame, [0, fps * 0.7, fps * 1.2], [0, 1, 1], {
    extrapolateRight: 'clamp',
  });
  const verticalOffset = interpolate(frame, [0, fps], [70, 0], {
    extrapolateRight: 'clamp',
  });
  const progress = interpolate(frame, [0, 90], [0, 100], {
    extrapolateRight: 'clamp',
  });

  return (
    <AbsoluteFill
      style={{
        alignItems: 'center',
        background: 'radial-gradient(circle at 76% 18%, #345477 0, #17283f 36%, #101923 100%)',
        color: '#f4f7fb',
        fontFamily: 'Arial, sans-serif',
        justifyContent: 'center',
        padding: 120,
      }}
    >
      <div
        style={{
          border: '1px solid #ffffff30',
          borderRadius: 36,
          opacity,
          padding: '72px 88px',
          transform: `translateY(${verticalOffset}px)`,
          width: '100%',
        }}
      >
        <div style={{color: '#9fe2d1', fontSize: 30, letterSpacing: 8, marginBottom: 32}}>
          INTERAX · VISUAL EXPLANATION
        </div>
        <div style={{fontSize: 72, fontWeight: 700, lineHeight: 1.2, whiteSpace: 'pre-wrap'}}>
          {scene}
        </div>
        <div style={{background: '#ffffff30', borderRadius: 8, height: 10, marginTop: 76}}>
          <div
            style={{
              background: '#9fe2d1',
              borderRadius: 8,
              height: '100%',
              width: `${progress}%`,
            }}
          />
        </div>
      </div>
    </AbsoluteFill>
  );
};
