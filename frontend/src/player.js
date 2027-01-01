import { AudioWorkletNodeSynthesizer } from 'js-synthesizer';
import { tickToSeconds, secondsToTick } from './midi.js';

let soundFontPromise;
function soundFont() {
  soundFontPromise ??= fetch(`${import.meta.env.BASE_URL}soundfonts/GeneralUser-GS.sf2`).then(response => {
    if (!response.ok) throw new Error('無法載入 SoundFont 音源');
    return response.arrayBuffer();
  }).catch(error => { soundFontPromise = null; throw error; });
  return soundFontPromise;
}

export class Player {
  constructor(onUpdate){this.onUpdate=onUpdate;this.midi=null;this.tick=0;this.playing=false;this.loading=false;this.volume=.55;this.timer=null;this.playRequest=0;}
  setMidi(midi, preserve=false){const tick=preserve?this.tick:0, playing=this.playing;this.pause();this.midi=midi;this.tick=Math.min(tick,midi.maxTick);if(playing)this.play().catch(error=>this.reportError(error));else this.update();}
  async initialize(){
    if(this.synth)return;
    if(this.initPromise)return this.initPromise;
    this.initPromise=this.createSynth();
    try { await this.initPromise; } finally { this.initPromise=null; }
  }
  async createSynth(){
    this.context ??= new AudioContext();
    if(!this.context.audioWorklet)throw new Error('瀏覽器不支援 AudioWorklet，請使用 localhost 或 HTTPS');
    const base=import.meta.env.BASE_URL;
    await this.context.audioWorklet.addModule(`${base}fluidsynth/libfluidsynth-2.4.6.js`);
    await this.context.audioWorklet.addModule(`${base}fluidsynth/js-synthesizer.worklet.js`);
    const synth=new AudioWorkletNodeSynthesizer(); synth.init(this.context.sampleRate);
    const node=synth.createAudioNode(this.context); node.connect(this.context.destination);
    try { await synth.loadSFont(await soundFont()); } catch(error) { node.disconnect(); synth.close(); throw error; }
    this.synth=synth;this.node=node;this.synth.setGain(this.volume*.5);
  }
  async play(){
    if(!this.midi||this.playing||this.loading)return;
    const request=++this.playRequest; this.loading=true;this.error=null;this.update();
    try {
      this.context ??= new AudioContext();
      await Promise.all([this.context.resume(), this.initialize()]);
      if(request!==this.playRequest||!this.midi)return;
      if(this.tick>=this.midi.maxTick)this.tick=0;
      this.synth.midiSystemReset();
      const state=[];
      for(const b of this.midi.banks ?? [])state.push({...b,type:'control'});
      for(const c of this.midi.controls ?? [])state.push({...c,type:'control'});
      for(const p of this.midi.programs ?? [])state.push({...p,type:'program'});
      for(const b of this.midi.bends ?? [])state.push({...b,type:'bend'});
      state.sort((a,b)=>a.tick-b.tick || (a.type==='control'?0:1)-(b.type==='control'?0:1));
      for(const event of state)if(event.tick<=this.tick)this.send(event);
      this.events=state.filter(event=>event.tick>this.tick);
      for(const note of this.midi.notes){
        if(note.end<=this.tick)continue;
        if(note.start<this.tick)this.send({type:'on',...note});
        else this.events.push({type:'on',tick:note.start,...note});
        this.events.push({type:'off',tick:note.end,...note});
      }
      this.events.sort((a,b)=>a.tick-b.tick || ({control:0,bend:0,program:1,off:2,on:3}[a.type]-{control:0,bend:0,program:1,off:2,on:3}[b.type]));
      this.eventIndex=0;this.playing=true;this.startTime=this.context.currentTime;this.startSeconds=tickToSeconds(this.midi,this.tick);
      this.pump();this.timer=setInterval(()=>this.pump(),15);
    } finally { if(request===this.playRequest){this.loading=false;this.update();} }
  }
  send(e){if(e.type==='control')this.synth.midiControl(e.channel,e.controller,e.value);else if(e.type==='program')this.synth.midiProgramChange(e.channel,e.program);else if(e.type==='bend')this.synth.midiPitchBend(e.channel,e.value);else if(e.type==='on')this.synth.midiNoteOn(e.channel,e.pitch,e.velocity);else this.synth.midiNoteOff(e.channel,e.pitch);}
  pump(){
    if(!this.playing)return;
    this.tick=Math.min(this.midi.maxTick,secondsToTick(this.midi,this.startSeconds+this.context.currentTime-this.startTime));
    while(this.eventIndex<this.events.length&&this.events[this.eventIndex].tick<=this.tick)this.send(this.events[this.eventIndex++]);
    if(this.tick>=this.midi.maxTick)this.pause();else this.update();
  }
  reportError(error){this.error=error instanceof Error?error.message:'無法啟動音訊播放';this.update();}
  update(){this.onUpdate?.(this);}
  pause(){
    this.playRequest++;this.loading=false;
    if(this.playing){this.tick=Math.min(this.midi.maxTick,secondsToTick(this.midi,this.startSeconds+this.context.currentTime-this.startTime));this.playing=false;}
    clearInterval(this.timer);this.synth?.midiAllSoundsOff();this.update();
  }
  seek(tick){const was=this.playing;this.pause();this.tick=Math.max(0,Math.min(tick,this.midi.maxTick));if(was)this.play().catch(error=>this.reportError(error));else this.update();}
  setVolume(volume){this.volume=volume;this.synth?.setGain(volume*.5);}
}
