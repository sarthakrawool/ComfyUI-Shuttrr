// Shuttrr node colours: violet for pictures, amber for video (the Shuttrr brand).
import { app } from "../../scripts/app.js";

const VIOLET = "#9C82E0";
const AMBER = "#F2A93B";
const INK = "#0B0B0C";

const THEME = {
  ShuttrrImage:    { color: VIOLET, bgcolor: "#2A2440", title: INK },
  ShuttrrVideo:    { color: AMBER,  bgcolor: "#352915", title: INK },
  ShuttrrGenerate: { color: VIOLET, bgcolor: "#2A2440", title: INK },
  ShuttrrUnload:   { color: "#4A3F6B", bgcolor: "#1E1B29" },
  ShuttrrMemory:   { color: "#4A3F6B", bgcolor: "#1E1B29" },
};

function paint(node, force) {
  const t = THEME[node?.comfyClass];
  if (!t) return;
  if (force || !node.color) node.color = t.color;
  if (force || !node.bgcolor) node.bgcolor = t.bgcolor;
}

app.registerExtension({
  name: "Shuttrr.Theme",
  // Dark title text on the light violet/amber title bars (LiteGraph reads it from the node class).
  beforeRegisterNodeDef(nodeType, nodeData) {
    const t = THEME[nodeData?.name];
    if (t?.title) nodeType.title_text_color = t.title;
  },
  nodeCreated(node) { paint(node, true); },
  loadedGraphNode(node) { paint(node, false); },
});
