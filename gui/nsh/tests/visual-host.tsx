import { cleanup, mount } from "nsh";
import { AppConfig } from "zeedle-nsh/native";
import { App } from "../ui/AppView";

// A platform test runs outside the app process. Restore settings on the host.
const original = AppConfig.load();
mount(() => {
  cleanup(() => {
    const error = AppConfig.save(original);
    if (error) throw new Error(error);
  });
  return <App />;
});
