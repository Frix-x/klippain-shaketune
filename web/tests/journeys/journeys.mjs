// What users do with the page, with real presses. A journey reads the page through its one door for the tests,
// `shaketunePage.state()`, and through what is on the screen.
import fs from 'node:fs';

const fixture = (name) => fs.readFileSync(new URL(`../fixtures/${name}`, import.meta.url));
const events = (name) => JSON.parse(fixture(`${name}.json`));
const demo = (slot) => fs.readFileSync(new URL(`../../printer/demo/${slot}.json`, import.meta.url), 'utf8');

const STATE = 'shaketunePage.state()';
const text = (selector) => `(document.querySelector(${JSON.stringify(selector)})?.innerText ?? '')`;
const shown = (selector) => `[...document.querySelectorAll(${JSON.stringify(selector)})].some((element) => element.offsetWidth)`;
const VERDICT = text('.verdict h2');
const BANNER = text('#banner');

/** The fake printer gives this result when the test of the events ends */
function prepareRun(printer, name, slot, more = {}) {
  const list = events(name);
  const result = list.find((event) => event.event === 'result');
  if (result) printer.files.set(result.path.split('/').at(-1), demo(slot));
  printer.next = { events: list, pauseAfter: Infinity, dies: false, refused: null, ...more };
  return list;
}

export const JOURNEYS = {
  /** Nothing measured: one button starts a test, and its result takes its place */
  async first_use({ browser, open, step, is, becomes }) {
    await open('#demo=empty');
    await step('open');
    await is('nothing measured', `${VERDICT} === 'Nothing measured yet' && Object.keys(${STATE}.printer.results).length === 0`);
    await is('the page opens on the simulated part, which says what it waits for', `${text('#stage h1')} === 'Simulated part' && document.querySelector('#rail [data-stop="part"]').getAttribute('aria-current') === 'true' && document.querySelectorAll('[data-part-needs]').length === 3 && shaketunePage.figures().some((one) => one.plate === 'example_part')`);
    await is('every goal is there from the first second, with its state', `document.querySelectorAll('[data-goal]').length === 5 && ${text('[data-goal="ringing"]')}.includes('Remove ringing') && /Not measured/.test(${text('[data-goal="lines"]')})`);
    await browser.press('[data-goal="ringing"]');
    await is('a goal opens in place, with the test that it needs first and a button for each of its tests', `${STATE}.view.stop === 'x' && document.querySelectorAll('.goal[data-open] [data-do="start"]').length === 2 && /Measure Y axis, 2 min/.test(${text('.goal[data-open]')})`);
    await browser.press('[data-goal="sensor"]');
    await is('six stops, one in the centre', `document.querySelectorAll('#rail [data-stop]').length === 7 && document.querySelectorAll('#rail [aria-current=true]').length === 1`);
    await is('the demonstration says that it is one', `${shown('.demo select')} && !${shown('[data-do="emergency-stop"]')}`);
    await browser.press('[data-stop="belts"]');
    await step('belts');
    await is('the stop is in the address', `location.hash === '#demo=empty&stop=belts' && ${text('#stage h1')} === 'Belts' && document.querySelector('[data-goal="belts"]').getAttribute('aria-expanded') === 'true'`);
    await is('one button, with its time', `${text('[data-do="start"]')} === 'Measure Belts, 4 min' && document.querySelectorAll('.go').length === 1`);
    await browser.press('.values summary');
    await step('values');
    await is('the values of the test are there for who wants them', `document.querySelector('.values [name="max_freq"]').value === '135' && /from \\[resonance_tester\\]/.test(${text('.values')})`);
    await browser.press('[data-do="start"]');
    await becomes('the test runs', `${STATE}.printer.run?.step === 'measuring'`);
    await step('running');
    await is('the centre says what is measured, and how far the test is', `${shown('.now progress')} && /Measuring belt [AB]\\s*[12] of 2/.test(${text('.now')}) && /left/.test(${text('.now')}) && ${shown('[data-do="stop"]')}`);
    await becomes('the curve of the first belt stays while the second one is measured', `shaketunePage.figures().some((one) => one.plate === 'live') && !!${STATE}.printer.run?.live?.before`);
    await step('live');
    await becomes('the result is there', `!${STATE}.printer.run && !!${STATE}.printer.results.belts`);
    await step('measured');
    await is('the verdict follows', `${VERDICT} === 'Nothing to look at' && /^Measure Belts again/.test(${text('[data-do="start"]')}) && /Belts score 9\\d%/.test(${text('.goal[data-open]')})`);
    await browser.back();
    await becomes('back goes to the stop before', `${STATE}.view.stop === 'sensor' && !${STATE}.view.part`);
    await browser.press('#rail [data-stop="part"]');
    await is('the part stays one press away', `${STATE}.view.part && ${text('#stage h1')} === 'Simulated part'`);
    await browser.press('[data-stop="y"]');
    await browser.reload();
    await becomes('a reload shows the same page', `globalThis.shaketunePage?.state().view.stop === 'y' && ${text('#stage h1')} === 'Y axis'`);
    await step('reloaded');
  },

  /** A measured printer: what to look at leads to its graph and to its explanation */
  async findings({ browser, open, step, is, becomes, phone }) {
    await open('#demo=voron');
    await becomes('the pages of the findings are read', `${text('.verdict li')} !== '' && !/Finding/.test(${text('.verdict')})`);
    await step('open');
    await is('the verdict counts what was found', `${VERDICT} === '2 things to look at, 1 can wait'`);
    await is('each stop has the sign of its result', `document.querySelectorAll('#rail .sign.look').length === 2`);
    await browser.press('[data-item="y:two_peaks"]');
    await step('finding');
    await is('the finding opens its stop and its page', `location.hash === '#demo=voron&stop=y&doc=two_peaks' && ${text('#doc h2')} === 'Two peaks'`);
    await is('its sentence has the values of this printer', `${text('#doc .lead')} === 'Something else moves at 58 Hz, besides the main peak at 36 Hz. A good axis has one peak.'`);
    await is('the page has the focus', `document.activeElement.id === 'doc'`);
    await is('the centre stays visible beside it', `${shown('#stage h1')}`);
    if (!phone) {
      await browser.key('Escape');
      await step('closed');
      await is('Escape closes it, and the focus goes back', `${STATE}.view.doc === null && document.activeElement.matches('.help')`);
      await browser.key('Enter');
      await step('help');
      await is('the keyboard opens the page of the test', `${STATE}.view.doc === 'input_shaper' && /shakes along one axis/.test(${text('#doc')})`);
    }
    await browser.press('[data-do="close-doc"]');
    await browser.press('[data-flag="rocking_carriage"]');
    await step('flag');
    await is('a flag of the centre opens its page', `/41% of its energy is on the x axis/.test(${text('#doc .lead')})`);
    await browser.back();
    await becomes('back closes the page', `${STATE}.view.doc === null`);
    await browser.press('[data-stop="motors"]');
    await step('motors');
    await is('the choice of the demonstration stays', `${STATE}.view.demo === 'voron' && ${text('#stage h1')} === 'Motors'`);
  },

  /** The graphs of a measured printer: every choice is visible, and a graph is read and zoomed by hand */
  async graphs({ browser, open, step, is, becomes, phone }) {
    const figure = (plate) => `shaketunePage.figures().find((one) => one.plate === '${plate}' && one.axis && one.axis.right - one.axis.left > 200)`;
    const MAIN = '#stage st-figure.main';
    await open('#demo=voron&stop=y');
    await becomes('the graph of the axis is drawn', figure('spectrum'));
    await step('axis');
    await is('each measurement has its small picture and its value', `document.querySelectorAll('#rail st-figure').length === 6 && /35\.6 Hz/.test(${text('[data-stop="y"]')})`);
    await is('the values are beside the graph', `/Resonance\\s*35\\.6 Hz/.test(${text('.facts')}) && /MZV 35\\.6 Hz/.test(${text('.facts')})`);
    await is('the choices are buttons, not a list', `document.querySelectorAll('#stage .seg button').length === 5 && !document.querySelector('#stage select')`);
    await browser.press('[data-choice="axes"]');
    await browser.press('[data-choice="db"]');
    await step('choices');
    await is('the choices are in the address', `location.hash === '#demo=voron&stop=y&variant=axes&scale=db'`);
    await browser.press('[data-choice="sum"]');
    await browser.press('[data-choice="root"]');
    await browser.press('[data-do="drawer"]');
    await becomes('the drawer opens on the spectrogram', figure('spectrogram'));
    await step('drawer');
    await is('the bar of the drawer is above its graph', `document.querySelector('.handle').getBoundingClientRect().bottom <= document.querySelector('.panel st-figure').getBoundingClientRect().top + 1`);
    if (phone) {
      await browser.pinch('.panel st-figure', 0.2, 0.6);
      await becomes('two fingers zoom', `${STATE}.view.zoom !== null`);
      await step('pinched');
      await browser.press('[data-do="drawer"]');
    } else {
      await browser.hover(MAIN, 0.5);
      await becomes('both graphs read the same frequency', `${figure('spectrum')}.cursor > 50 && ${figure('spectrum')}.cursor === ${figure('spectrogram')}.cursor`);
      await browser.drag(MAIN, 0.25, 0.5);
      await becomes('a drag zooms, in the address too', `${STATE}.view.zoom !== null && /zoom=/.test(location.hash)`);
      await step('zoomed');
      await is('both graphs show the same part', `${figure('spectrum')}.axis.min > 20 && ${figure('spectrum')}.axis.min === ${figure('spectrogram')}.axis.min && ${figure('spectrum')}.axis.max === ${figure('spectrogram')}.axis.max`);
      await browser.doublePress(MAIN);
      await becomes('a double press shows everything again', `${STATE}.view.zoom === null`);
      await browser.evaluate(`document.querySelector(${JSON.stringify(MAIN)}).focus()`);
      await browser.key('ArrowRight');
      await browser.key('+');
      await becomes('the keyboard reads and zooms', `${figure('spectrum')}.cursor > 0 && ${STATE}.view.zoom !== null`);
      await browser.key('0');
      await becomes('and shows everything again', `${STATE}.view.zoom === null`);
    }
    await browser.press('[data-do="table"]');
    await step('table');
    await is('the values of the graph are a table', `document.querySelectorAll('.table table').length === 3 && /Values used for this test/.test(${text('.table')}) && /58\\.4 Hz/.test(${text('.table')}) && !${shown(MAIN)}`);
    await browser.press('[data-do="table"]');
    for (const [stop, plate] of [['sensor', 'sensor'], ['belts', 'belts'], ['x', 'spectrum'], ['hold', 'held'], ['motors', 'motors']]) {
      await browser.press(`#rail [data-stop="${stop}"]`);
      await becomes(`the graph of ${stop} is drawn`, figure(plate));
      await step(stop);
      if (stop !== 'belts' || phone) continue;
      // The two graphs of the belts read the same frequency, whichever one is under the hand
      const cursors = `[...document.querySelectorAll('#stage st-figure')].map((one) => one.cursor)`;
      if (!(await browser.evaluate(`${STATE}.view.drawer`))) await browser.press('[data-do="drawer"]');
      await browser.hover(MAIN, 0.3);
      await becomes('the frequency read above is shown on one belt against the other', `${cursors}.length === 2 && ${cursors}[0] > 20 && ${cursors}[0] === ${cursors}[1]`);
      const above = await browser.evaluate(`${cursors}[0]`);
      await browser.hover('.panel st-figure', 0.8);
      await becomes('and a point read below is shown above', `${cursors}[0] === ${cursors}[1] && ${cursors}[0] !== ${above}`);
      await browser.press('.panel st-figure');
      const kept = await browser.evaluate(`${cursors}[0]`);
      await browser.hover(MAIN, 0.6);
      await is('a click keeps the reading line', `${cursors}[0] === ${kept} && ${cursors}[1] === ${kept}`);
      await step('belts-kept');
      await browser.press('[data-do="drawer"]');
      await browser.press('[data-do="drawer"]');
      await becomes('a graph that opens shows the line that was kept', `${cursors}.length === 2 && ${cursors}[0] === ${kept} && ${cursors}[1] === ${kept}`);
      await browser.press('#rail [data-stop="sensor"]');
      await browser.press('#rail [data-stop="belts"]');
      await becomes('another measurement lets it go', `${STATE}.kept === null && !${cursors}.includes(${kept})`);
      await browser.press('.panel st-figure');
      await becomes('a click keeps it again', `${STATE}.kept !== null`);
      await browser.key('Escape');
      await browser.hover(MAIN, 0.6);
      await becomes('until Escape', `${cursors}[0] !== ${kept} && ${cursors}[0] === ${cursors}[1]`);
      await browser.press('[data-do="drawer"]');
    }
    await browser.press('[data-choice="frequencies"]');
    await step('motors-frequencies');
    await browser.press('[data-choice="speeds"]');
    if (!(await browser.evaluate(`${STATE}.view.drawer`))) await browser.press('[data-do="drawer"]');
    // The map of every direction is computed by the core of the page: its picture has colours when it is there
    await becomes('the core computes the map of the motors', `(() => { const canvas = document.querySelector('.panel canvas'); if (!canvas) return false; const [red, green, blue] = canvas.getContext('2d').getImageData(canvas.width / 2, canvas.height / 2, 1, 1).data; return red + green + blue > 60; })()`);
    await step('motors-map');
  },

  /** A recording and a result dropped on the page, and a file that is not one */
  async file({ browser, open, step, is, becomes }) {
    await open('#demo=empty&stop=belts');
    await browser.dropFile('axes_map_20270101_211937.stdata', fixture('axes_map.stdata'));
    await becomes('the recording is analyzed in the page', `${STATE}.printer.source === 'file' && !!${STATE}.printer.results.sensor`);
    await step('recording');
    await is('the page goes to its result', `${STATE}.view.stop === 'sensor' && ${STATE}.printer.results.sensor.result.data.axes_map === '-z, y, x'`);
    await is('nothing can be started from a file', `!${shown('[data-do="start"]')} && /Read from a file/.test(${text('.goal[data-open]')})`);
    await is('the name of the file is at the top', `/axes_map_20270101_211937/.test(${text('.who')})`);
    await browser.dropFile('y.json', Buffer.from(demo('y')));
    await becomes('a result is shown as it is', `${STATE}.view.stop === 'y' && ${STATE}.printer.results.y?.result.findings.length === 2`);
    await step('result');
    await browser.dropFile('holiday.stdata', Buffer.from('not a recording'));
    await becomes('a wrong file says what to do', `/does not say which test made it/.test(${BANNER})`);
    await step('wrong');
    await browser.press('[data-do="close-file"]');
    await becomes('closing the file gives the printer back', `${STATE}.printer.source === 'demo' && ${STATE}.printer.link === 'ready'`);
    await step('closed');
  },

  /** A real printer: a test from its start to its result, with the events of a real test */
  async printer_test({ browser, printer, open, step, is, becomes }) {
    const list = prepareRun(printer, 'run_input_shaper_y', 'y', { pauseAfter: 8 });
    // The spectrum so far, as the program sends it about three times per second
    const psd = JSON.parse(demo('y')).data.psd_sum;
    const frame = (seconds) => ({ event: 'frame', frame: { measurement: 'axis_Y', subject: { type: 'axis', value: 'y' }, seconds, freqs: { start: 0, step: 1.6, len: psd.length }, psd: psd.map((value) => value * seconds), peak_freq: 35 } });
    list.splice(6, 0, frame(10), frame(20));
    await open('#stop=y');
    await step('open');
    await is('the printer has its name and the emergency stop', `${text('.who')} === 'testprinter' && ${shown('[data-do="emergency-stop"]')} && !${shown('.demo')}`);
    await browser.press('[data-do="start"][data-slot="y"]');
    await becomes('the test measures', `${STATE}.printer.run?.step === 'measuring'`);
    await step('measuring');
    await is('the stop of the test is beside the emergency stop', `(() => { const [stop, emergency] = ['stop', 'emergency-stop'].map((name) => document.querySelector('[data-do="' + name + '"]').getBoundingClientRect()); return Math.abs(stop.top - emergency.top) < 2 && emergency.left - stop.right < 20; })()`);
    await is('the time left comes from the program', `/0:1\\d left/.test(${text('.now')}) && /Measuring along Y/.test(${text('.now')})`);
    await becomes('the curve is drawn as it is measured, with the frequency of the moment', `shaketunePage.figures().some((one) => one.plate === 'live') && ${STATE}.printer.run.live?.now.seconds === 20`);
    await is('no other test can start', `!${shown('[data-do="start"]')}`);
    if (!printer.calls.includes('server.shaketune.watch')) throw new Error('the page did not ask for the frames of the test that it shows');
    printer.resume();
    await becomes('the result is read from the printer', `!${STATE}.printer.run && ${STATE}.printer.results.y?.result.data.subject.value === 'y'`);
    await step('result');
    await is('no message for a test that went well', `!${shown('#banner')}`);
  },

  /** A held frequency starts at the second peak that was found, on its axis, and the user can change both */
  async printer_hold({ browser, printer, open, step, is, becomes }) {
    printer.files.set('history.jsonl', JSON.stringify({ date: '20270101_205809', test: 'input_shaper', axis: 'y', result: '/home/pi/printer_data/config/ShakeTune_results/input_shaper_y_20270101_205809.json' }));
    printer.files.set('input_shaper_y_20270101_205809.json', demo('y'));
    prepareRun(printer, 'run_stopped', 'hold', { pauseAfter: 3 });
    await open('#stop=hold');
    await becomes('the last result of the axis is read from the history', `!!${STATE}.printer.results.y`);
    await step('hold');
    await is('the second peak of Y is proposed', `document.querySelector('[name=frequency]').value === '58.4' && document.querySelector('[name=axis]:checked').value === 'y'`);
    await browser.press('[data-do="start"]');
    await becomes('the test starts with these values', `${STATE}.printer.run?.slot === 'hold'`);
    const { test } = printer.running;
    if (test.kind !== 'static_frequency' || test.axis !== 'y' || test.frequency !== 58.4 || test.seconds !== 30) throw new Error(`wrong test: ${JSON.stringify(test)}`);
  },

  /** The values of a test can be changed: the program accepts them or says which one it refuses */
  async printer_values({ browser, printer, open, step, is, becomes }) {
    printer.next = { events: [{ event: 'status', step: 'reading' }, { event: 'error', code: 'invalid_parameter', values: { name: 'max_freq' } }], pauseAfter: Infinity, dies: false, refused: null };
    await open('#stop=belts');
    await browser.press('.values summary');
    const type = (name, value) => browser.evaluate(`(() => { const field = document.querySelector('.values [name="${name}"]'); field.value = '${value}'; field.dispatchEvent(new Event('change', { bubbles: true })); })()`);
    await type('max_freq', '9000');
    await type('place', '100, 120, 30');
    await type('hz_per_sec', 'fast');
    await becomes('a changed value is marked, with the proposed one beside it', `/changed/.test(${text('.values summary')}) && /proposed: 135/.test(${text('.values')}) && document.querySelectorAll('.values [data-changed]').length === 2`);
    await is('the button does not say the time of other values', `${text('[data-do="start"]')} === 'Measure Belts'`);
    await step('changed');
    await is('what is not a number is not kept', `document.querySelector('.values [name="hz_per_sec"]').value === '1'`);
    await browser.press('[data-do="start"]');
    await becomes('the program refuses, and the page says it beside the value', `/A value of the test is not accepted/.test(${text('.values .refused')})`);
    await step('refused');
    const { test } = printer.lastRun;
    if (test.max_freq !== 9000 || test.place.join() !== '100,120,30' || test.hz_per_sec !== 1) throw new Error(`wrong test: ${JSON.stringify(test)}`);
    await browser.press('[data-do="proposed-values"]');
    await is('one button goes back to the proposed values', `document.querySelector('.values [name="max_freq"]').value === '135' && !/changed/.test(${text('.values summary')})`);
  },

  /** What keeps a test from starting is said where the button was */
  async printer_refusals({ browser, printer, open, step, is, becomes }) {
    printer.homed = '';
    await open('#stop=x');
    await step('not-homed');
    await is('not homed', `!${shown('[data-do="start"]')} && /The printer is not homed\\.\\s*Home all the axes/.test(${text('[data-refusal]')})`);
    printer.setStatus({ toolhead: { homed_axes: 'xyz' } });
    await becomes('homing brings the button', shown('[data-do="start"]'));
    printer.setStatus({ print_stats: { state: 'printing' } });
    await becomes('a print takes it away', `/A print runs or is paused/.test(${text('[data-refusal]')})`);
    await step('printing');
    printer.setStatus({ print_stats: { state: 'complete' } });
    await becomes('the end of the print brings it back', shown('[data-do="start"]'));
    printer.next.refused = 'program_changed';
    await browser.press('[data-do="start"]');
    await becomes('a refused start is told', `/is not the one of its release/.test(${BANNER})`);
    await step('refused');
    await browser.press('[data-do="close-end"]');
    await is('the message can be closed', `!${shown('#banner')}`);
  },

  /** A stop in the middle of a test: the printer is put back, and the page says so calmly */
  async printer_stop({ browser, printer, open, step, is, becomes }) {
    prepareRun(printer, 'run_stopped', 'x', { pauseAfter: 6 });
    await open('#stop=x');
    await browser.press('[data-do="start"]');
    await becomes('the test measures', `${STATE}.printer.run?.step === 'measuring'`);
    await browser.press('[data-do="stop"]');
    await becomes('the test was stopped', `!${STATE}.printer.run && ${STATE}.printer.lastEnd?.failure.code === 'stopped'`);
    await step('stopped');
    await is('a calm message, and nothing to restore', `/The test was stopped/.test(${BANNER}) && document.querySelector('#banner').className === 'note' && !${shown('[data-do="restore"]')}`);
    await is('the test can start again', shown('[data-do="start"]'));
  },

  /** The program dies during a test: one button puts the printer back */
  async printer_died({ browser, printer, open, step, is, becomes }) {
    prepareRun(printer, 'run_stopped', 'x', { pauseAfter: 6, dies: true });
    await open('#stop=x');
    await browser.press('[data-do="start"]');
    await becomes('the page says that the printer must be put back', `${STATE}.printer.needsRestore && !${STATE}.printer.run`);
    await step('died');
    await is('one button, and no start before it', `${shown('[data-do="restore"]')} && !${shown('[data-do="start"]')} && /still has its settings/.test(${BANNER})`);
    printer.next.restorePauses = true;
    await browser.press('[data-do="restore"]');
    await becomes('the page says that the printer is being put back', `/is being put back/.test(${BANNER}) && !${shown('[data-do="restore"]')} && !${shown('[data-do="start"]')}`);
    await step('restoring');
    printer.resume();
    await becomes('the printer is back', `!${STATE}.printer.needsRestore && !${STATE}.printer.run`);
    await step('restored');
    await is('a test can start again', shown('[data-do="start"]'));
  },

  /** A page that is loaded again in the middle of a test finds it, and sees its end */
  async printer_reload({ browser, printer, open, step, is, becomes }) {
    prepareRun(printer, 'run_belts', 'belts', { pauseAfter: 7 });
    await open('#stop=belts');
    await browser.press('[data-do="start"]');
    await becomes('the second belt is measured', `${STATE}.printer.run?.measurement?.index === 2`);
    await browser.reload();
    await becomes('the page finds the test again', `globalThis.shaketunePage?.state().printer.run?.step === 'measuring'`);
    await step('found');
    await is('with its place in the test and its time left', `${STATE}.printer.run.measurement.index === 2 && /Measuring belt B\\s*2 of 2/.test(${text('.now')}) && /0:\\d\\d left/.test(${text('.now')}) && ${shown('[data-do="stop"]')}`);
    printer.resume();
    await becomes('and its result', `!${STATE}.printer.run && !!${STATE}.printer.results.belts`);
    await step('result');
  },

  /** Moonraker goes away and comes back */
  async printer_offline({ printer, open, step, is, becomes }) {
    await open('#stop=motors');
    printer.disconnect();
    await becomes('the page says that Moonraker is gone', `/Moonraker does not answer/.test(${BANNER})`);
    await step('offline');
    await is('nothing can be started', `!${shown('[data-do="start"]')}`);
    printer.online = true;
    await becomes('it comes back by itself', `${STATE}.printer.link === 'ready' && !${shown('#banner')}`);
    await step('online');
    await is('with its button', shown('[data-do="start"]'));
  },

  /** A page and a component of two versions */
  async printer_versions({ printer, open, step, is }) {
    printer.version = '8.0.1';
    await open('#stop=x');
    await step('versions');
    await is('the page says what to restart', `/Moonraker still runs the old version/.test(${BANNER}) && /Restart Moonraker/.test(${BANNER})`);
    await is('no test can start', `!${shown('[data-do="start"]')} && /versions/.test(${text('[data-refusal]')})`);
  },
};
