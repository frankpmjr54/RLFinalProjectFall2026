const $=id=>document.getElementById(id);let config, playback=null,frame=0,timer=null,paused=false,trainingStatus='idle';
let evaluationRun;
let renderedPositions;
async function api(path,method='GET',body){const r=await fetch('/api/'+path,{method,headers:{'Content-Type':'application/json'},...(body===undefined?{}:{body:JSON.stringify(body)})});const data=await r.json();if(!r.ok)throw Error(data.error||r.statusText);return data;}
function notice(text){$('notice').textContent=text;$('notice').style.display='block';setTimeout(()=>$('notice').style.display='none',6000);}
function fields() {
    const form = $('settings');
    const labels = {episodes: 'Training episodes', retain_messages: 'Message memory',
        communication_mode: 'Communication actions', learning_rate: 'Tabular learning rate (Q / SARSA)',
        dqn_learning_rate: 'DQN learning rate'};
    form.replaceChildren();
    for (const [key, value] of Object.entries(config)) {
        const label = document.createElement('label');
        label.textContent = labels[key] ?? key.replaceAll('_', ' ');
        const input = document.createElement(
            ['algorithm', 'retain_messages', 'communication_mode'].includes(key) ? 'select' : 'input');
        input.name = key;
        if (key === 'algorithm') {
            input.add(new Option('Q-learning', 'q_learning'));
            input.add(new Option('Deep Q-learning (DQN)', 'deep_q_learning'));
            input.add(new Option('SARSA', 'sarsa'));
        } else if (key === 'retain_messages') {
            input.add(new Option('One decision', 'false'));
            input.add(new Option('Remember last position', 'true'));
        } else if (key === 'communication_mode') {
            input.add(new Option('Separate actions', 'separate'));
            input.add(new Option('Move + communicate', 'move_and_communicate'));
        } else {
            input.type = Array.isArray(value) ? 'text' : 'number';
            input.step = 'any';
            if (key === 'episodes') {
                input.min = 1;
                input.max = 200000;
                input.step = 1;
                input.required = true;
            }
        }
        input.value = Array.isArray(value) ? value.join(', ') : value;
        label.append(input);
        form.append(label);
    }
    $('raw').value = JSON.stringify(config, null, 2);
}
function grid(n,goal,state){const board=$('grid');board.style.gridTemplateColumns=`repeat(${n},1fr)`;board.replaceChildren();for(let y=0;y<n;y++)for(let x=0;x<n;x++){const cell=document.createElement('div');cell.className='cell';if(x===goal[0]&&y===goal[1]){cell.classList.add('goal');cell.textContent='★';}if(state)state.positions.forEach((p,i)=>{if(p[0]===x&&p[1]===y){const dot=document.createElement('span');dot.className='agent '+(i?'b':'a');dot.textContent=i?'B':'A';cell.append(dot);}});board.append(cell);}}
function show() {
    if (!playback) return;
    const s = playback.frames[frame];
    const last = playback.frames.length - 1;
    const positions = s.positions.flat().join(',');
    if (positions !== renderedPositions) {
        grid(playback.grid_size, playback.goal, s);
        renderedPositions = positions;
    }

    let action = 'Starting positions';
    if (frame > 0) {
        const agent = s.acting_agent;
        const previous = playback.frames[frame - 1];
        const name = agent ? 'Agent B' : 'Agent A';
        const stayed = s.positions[agent].every((coordinate, axis) => coordinate === previous.positions[agent][axis]);
        if (previous.arrivals[agent] !== null) action = `${name} already at goal`;
        else if (stayed && /^(up|down|left|right)\b/.test(s.action)) action = `${name}: ${s.action} (move blocked)`;
        else action = `${name}: ${s.action}`;
    }
    const finished = s.synchronized ? 'Synchronized!'
        : playback.success ? 'Both arrived outside the synchronization window' : 'Time limit reached';
    $('frame').textContent = [
        `Frame ${frame + 1} / ${last + 1}`, `Round ${s.turn}`, action,
        `Messages: ${s.messages_sent}`, frame === last ? finished : paused ? 'Paused' : 'Playing',
    ].join(' · ');
    $('observation').textContent = 'Received positions — ' + s.messages.map((message, i) =>
        `${i ? 'B' : 'A'}: ${message ? '(' + message.join(', ') + ')' : 'unknown'}`).join(' | ');
    $('seek').value = frame;
    $('next-frame').disabled = frame === last;
    $('play').textContent = frame === last ? 'Replay' : paused ? 'Resume playback' : 'Pause playback';
}

function tick() {
    clearTimeout(timer);
    if (!playback || paused || frame >= playback.frames.length - 1) return;
    timer = setTimeout(() => {
        frame++;
        show();
        tick();
    }, Number($('speed').value));
}
function chart(metrics){const c=$('chart'),ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);ctx.strokeStyle='#34434a';for(let y=10;y<180;y+=40){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(900,y);ctx.stroke();}ctx.strokeStyle='#a6edbc';ctx.lineWidth=2;ctx.beginPath();metrics.forEach((m,i)=>{let x=i/Math.max(1,metrics.length-1)*900,y=170-m.synchronized*160;i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();}
async function showEvaluations() {
    const results = await api('evaluations');
    const columns = [results.q_learning, results.deep_q_learning, results.sarsa];
    for (const row of $('evaluation-table').tBodies[0].rows) {
        const metric = row.dataset.metric;
        columns.forEach((summary, index) => {
            const value = metric === 'communication_mode'
                ? summary?.environment.communication_mode : summary?.[metric];
            let display = '—';
            if (value != null) {
                if (metric === 'coordinated_success') display = (100 * value).toFixed(1) + '%';
                else if (metric === 'communication_mode') {
                    display = value === 'separate' ? 'Separate actions' : 'Move + communicate';
                }
                else if (metric.startsWith('avg_')) display = value.toFixed(2);
                else display = value.toLocaleString();
            }
            row.cells[index + 1].textContent = display;
        });
    }
    const available = columns.filter(Boolean);
    const reference = available[0];
    const differences = [];
    if (reference) {
        if (available.some(run => JSON.stringify(run.environment) !== JSON.stringify(reference.environment))) {
            differences.push('different environment or reward settings');
        }
        if (available.some(run => run.training_episodes !== reference.training_episodes)) {
            differences.push('different training episode counts');
        }
    }
    const note = $('evaluation-comparison-note');
    note.hidden = differences.length === 0;
    note.textContent = differences.length ? 'These runs used ' + differences.join(' and ') + '.' : '';
}

function showPolicy() {
    const {grid_size: size, policy} = playback;
    const agent = Number($('policy-agent').value);
    const board = $('policy-grid');
    board.style.gridTemplateColumns = `repeat(${size}, minmax(44px, 1fr))`;
    board.replaceChildren();
    $('policy-detail').textContent = 'Select a cell to see its action values.';
    const symbols = {up: '↑', down: '↓', left: '←', right: '→', wait: '•', communicate: '↗'};
    policy.agents[agent].forEach((cell, index) => {
        const button = document.createElement('button');
        const location = `(${index % size}, ${Math.floor(index / size)})`;
        const best = cell.best.map(action => policy.actions[action]);
        const choice = best[0]?.split(' + ');
        const symbol = choice ? symbols[choice[0]] + (choice.length > 1 ? '+' : '') : '—';
        button.type = 'button';
        button.textContent = cell.terminal ? '★' : symbol + (best.length > 1 ? '*' : '');
        button.title = cell.terminal ? `${location} Goal`
            : cell.value === null ? `${location} Unvisited`
            : `${location} V = ${cell.value.toFixed(2)}. Best: ${best.join(', ')}`;
        button.onclick = () => {
            const values = cell.q?.map((value, action) => `${policy.actions[action]} ${value.toFixed(2)}`);
            $('policy-detail').textContent = button.title + (values ? ' · ' + values.join(' · ') : '');
        };
        board.append(button);
    });
}

function drawStepsToGo() {
    const curve = playback.steps_to_go;
    const canvas = $('steps-curve');
    const ctx = canvas.getContext('2d');
    const left = 45, right = canvas.width - 15, top = 15, bottom = canvas.height - 40;
    const maxSteps = Math.max(1, ...curve[0].map(value => value ?? 0));
    const elapsed = Math.max(1, curve.length - 1);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.font = '16px system-ui';
    ctx.fillStyle = '#c6d4d9';
    ctx.strokeStyle = '#465961';
    ctx.beginPath();
    ctx.moveTo(left, top);
    ctx.lineTo(left, bottom);
    ctx.lineTo(right, bottom);
    ctx.stroke();
    ctx.fillText(maxSteps, 4, top + 10);
    ctx.fillText('0', 4, bottom);
    ctx.fillText('Playback turn slots elapsed', left, bottom + 28);
    ctx.textAlign = 'right';
    ctx.fillText(elapsed, right, bottom + 28);
    ctx.textAlign = 'left';
    ['#82c8fb', '#f7a987'].forEach((color, agent) => {
        if (curve[0][agent] === null) return;
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.beginPath();
        curve.forEach((values, index) => {
            const x = left + index / elapsed * (right - left);
            const y = bottom - values[agent] / maxSteps * (bottom - top);
            if (index) ctx.lineTo(x, y);
            else ctx.moveTo(x, y);
        });
        ctx.stroke();
    });
    ctx.lineWidth = 1;
    $('steps-summary').textContent = curve[0].map((steps, agent) => {
        const name = agent === 0 ? 'Agent A' : 'Agent B';
        return steps === null ? `${name} did not reach the goal` : `${name} reached the goal in ${steps} actions`;
    }).join(' · ');
}

async function poll() {
    try {
        const s = await api('status');
        trainingStatus = s.status;
        $('status').textContent = s.status === 'evaluating'
            ? `Evaluating · ${s.evaluation_completed}/${s.evaluation_total} episodes`
            : `${s.status} · ${s.completed}/${s.total || 0} training episodes`;
        $('progress').max = s.total || 1;
        $('progress').value = s.completed;
        $('train').disabled = ['training', 'paused', 'stopping', 'evaluating'].includes(s.status);
        $('pause').disabled = $('stop').disabled = !['training', 'paused'].includes(s.status);
        $('pause').textContent = s.status === 'paused' ? 'Resume training' : 'Pause training';
        $('run').textContent = s.error || (s.run_id ? `Run ${s.run_id} · artifacts saved under runs/` : '');
        const m = s.metrics.at(-1);
        if (m) {
            $('metrics').innerHTML = `<div><strong>${(m.synchronized*100).toFixed(1)}%</strong>Synchronized</div><div><strong>${(m.success*100).toFixed(1)}%</strong>Both reached goal</div><div><strong>${m.reward.toFixed(1)}</strong>Mean team reward</div><div><strong>${m.messages.toFixed(1)}</strong>Messages / episode</div>`;
            chart(s.metrics);
        }
        if (evaluationRun === undefined || (s.status === 'complete' && evaluationRun !== s.run_id)) {
            await showEvaluations();
            evaluationRun = s.status === 'complete' ? s.run_id : null;
        }
    } catch (e) {
        notice(e.message);
    }
    setTimeout(poll, 1000);
}
function handler(id,fn){$(id).onclick=async()=>{try{await fn();}catch(e){notice(e.message);}};}
handler('save', async () => {
    if (!$('settings').reportValidity()) return;
    const next = {...config};
    for (const {name, value} of $('settings').elements) {
        if (name === 'algorithm' || name === 'communication_mode') next[name] = value;
        else if (name === 'goal') next[name] = value.split(',').map(Number);
        else if (name === 'retain_messages') next[name] = value === 'true';
        else next[name] = Number(value);
    }
    config = await api('settings', 'PUT', next);
    fields();
    notice('Settings saved for the next run.');
});
handler('apply',async()=>{config=await api('settings','PUT',JSON.parse($('raw').value));fields();notice('JSON settings saved.');});
handler('train',async()=>{await api('train','POST');notice('Background training started with saved settings.');});
handler('pause',()=>api('control/'+(trainingStatus==='paused'?'resume':'pause'),'POST'));
handler('stop',()=>api('control/stop','POST'));
$('play').disabled = $('reset').disabled = true;
$('reset').parentElement.insertAdjacentHTML('afterend', `
    <div id="playback-navigation" hidden>
        <label>Playback position <input id="seek" type="range" min="0" max="1" value="0" step="1"></label>
        <button id="next-frame" type="button">Next frame</button>
    </div>
`);
handler('watch', async () => {
    playback = await api('playback', 'POST', {seed: Math.floor(Math.random() * 2147483647)});
    frame = 0;
    paused = false;
    renderedPositions = undefined;
    $('seek').max = playback.frames.length - 1;
    $('play').disabled = $('reset').disabled = false;
    $('playback-navigation').hidden = false;
    show();
    tick();
    $('policy-analysis').hidden = false;
    showPolicy();
    drawStepsToGo();
});
$('policy-agent').onchange = showPolicy;
handler('play', () => {
    if (frame === playback.frames.length - 1) {
        frame = 0;
        paused = false;
    } else {
        paused = !paused;
    }
    show();
    tick();
});
handler('reset', () => {
    frame = 0;
    show();
    tick();
});
function seekPlayback(index) {
    frame = index;
    paused = true;
    show();
    tick();
}
handler('next-frame', () => seekPlayback(frame + 1));
$('seek').oninput = event => seekPlayback(Number(event.target.value));
$('speed').oninput=tick;
(async()=>{try{config=await api('settings');fields();grid(config.grid_size,config.goal);poll();}catch(e){notice(e.message);}})();
