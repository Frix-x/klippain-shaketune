// A canvas that draws nothing and remembers what was asked: enough to run the plates without a browser.

/** A drawing context that records the words written on it and the calls made */
export function createContext() {
  const calls = [];
  const words = [];
  const boxes = [];
  const context = new Proxy(
    {},
    {
      get(target, name) {
        if (name === 'calls') return calls;
        if (name === 'words') return words;
        if (name === 'boxes') return boxes;
        if (name in target) return target[name];
        if (name === 'measureText') return (text) => ({ width: text.length * 7 });
        if (name === 'createLinearGradient') return () => ({ addColorStop() {} });
        if (name === 'createImageData') return (width, height) => ({ data: new Uint8ClampedArray(width * height * 4) });
        return (...args) => {
          calls.push(name);
          if (name === 'fillText') {
            words.push(args[0]);
            // The place of the words, with the width that measureText gives here
            const [text, x, y] = args;
            const size = Number(/(\d+(?:\.\d+)?)px/.exec(target.font ?? '')?.[1] ?? 10);
            const width = text.length * 7;
            const left = target.textAlign === 'right' ? x - width : target.textAlign === 'center' ? x - width / 2 : x;
            boxes.push({ text, left, right: left + width, top: y - size * 0.8, bottom: y + 1 });
          }
          if (args.some((value) => typeof value === 'number' && Number.isNaN(value))) throw new Error(`${String(name)} got a value that is not a number`);
        };
      },
      set(target, name, value) {
        target[name] = value;
        return true;
      },
    },
  );
  return context;
}

/** The picture of a map is made off the screen: here it only keeps its size */
export function installOffscreenCanvas() {
  globalThis.OffscreenCanvas ??= class {
    constructor(width, height) {
      Object.assign(this, { width, height });
    }
    getContext() {
      return createContext();
    }
  };
}

export const PALETTE = Object.fromEntries(
  ['ground', 'text', 'muted', 'faint', 'line', 'minor', 'mark', 'first', 'second', 'third', 'both'].map((name) => [name, `#${name}`]),
);
