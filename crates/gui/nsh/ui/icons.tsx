import { Image } from "nsh";
import { Music } from "zeedle-nsh/native";

const icons = {
  arrowDown: Music.sharedSvg("arrow-down.svg"),
  arrowUp: Music.sharedSvg("arrow-up.svg"),
  captions: Music.sharedSvg("captions.svg"),
  check: Music.sharedSvg("check.svg"),
  circleAlert: Music.sharedSvg("circle-alert.svg"),
  circleHelp: Music.sharedSvg("circle-help.svg"),
  listMusic: Music.sharedSvg("list-music.svg"),
  moon: Music.sharedSvg("moon.svg"),
  minus: Music.sharedSvg("minus.svg"),
  panelLeftClose: Music.sharedSvg("panel-left-close.svg"),
  panelLeftOpen: Music.sharedSvg("panel-left-open.svg"),
  pause: Music.sharedSvg("pause.svg"),
  play: Music.sharedSvg("play.svg"),
  repeat: Music.sharedSvg("repeat.svg"),
  repeat2: Music.sharedSvg("repeat-2.svg"),
  search: Music.sharedSvg("search.svg"),
  settings: Music.sharedSvg("settings.svg"),
  shuffle: Music.sharedSvg("shuffle.svg"),
  skipBack: Music.sharedSvg("skip-back.svg"),
  skipForward: Music.sharedSvg("skip-forward.svg"),
  square: Music.sharedSvg("square.svg"),
  sun: Music.sharedSvg("sun.svg"),
  volume2: Music.sharedSvg("volume-2.svg"),
  x: Music.sharedSvg("x.svg"),
};

export type LucideName = keyof typeof icons;

export function LucideIcon(props: { name: LucideName; size?: number; color: string }) {
  return (
    <Image
      src={icons[props.name]}
      style={{ width: props.size ?? 18, height: props.size ?? 18, tintColor: props.color }}
    />
  );
}
