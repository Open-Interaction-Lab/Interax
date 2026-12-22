import {Composition} from 'remotion';
import {InteraxScene} from './scene';
import settings from '../render.json';

export const RemotionRoot = () => (
  <Composition
    id="InteraxScene"
    component={InteraxScene}
    durationInFrames={Math.round(settings.max_duration_seconds * settings.fps)}
    fps={settings.fps}
    width={settings.width}
    height={settings.height}
    defaultProps={{scene: 'An animated teaching scene'}}
  />
);
