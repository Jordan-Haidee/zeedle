import { Slider } from "nsh/base";
import type { Accessor } from "nsh";
import { Text } from "./Text";
import { timeLabel } from "../format";

type ProgressSliderProps = {
  position: Accessor<number>;
  duration: Accessor<number>;
  label: string;
  onChange: (position: number) => void;
  onChangeEnd: (position: number) => void;
};

function ProgressThumbTime(props: { position: Accessor<number> }) {
  return (
    <Text
      testID="progress-thumb-time"
      class="absolute -left-3.5 -top-7 w-12 whitespace-nowrap rounded-md bg-popover px-1.5 py-0.5 text-center text-xs text-popover-foreground opacity-0 shadow-sm group-data-dragging:opacity-100 group-focus-visible:opacity-100"
    >
      {timeLabel(props.position())}
    </Text>
  );
}

export function ProgressSlider(props: ProgressSliderProps) {
  return (
    <Slider
      accessibilityLabel={props.label}
      value={props.duration() > 0 ? Math.max(0, Math.min(props.duration(), props.position())) : 0}
      min={0}
      max={props.duration()}
      step={0}
      onChange={({ value }) => props.onChange(value as number)}
      onChangeEnd={({ value }) => props.onChangeEnd(value as number)}
      class="-my-2.5 h-6 w-full"
      trackClass="h-6 justify-center bg-transparent"
      indicatorClass="h-1 bg-track"
      rangeClass="h-1 bg-primary"
      thumbClass="size-5 rounded-full border-[3px] border-track-thumb-border bg-primary"
      renderThumb={() => <ProgressThumbTime position={props.position} />}
    />
  );
}
