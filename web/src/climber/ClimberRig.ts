import * as THREE from 'three';
import type { BodyFrame, Vec3 } from '../sim/ClimbSim';
import type { ViewportUniform } from '../scene/dotMaterial';
import type { DotStyle } from '../scene/dots';
import { Skeleton, TOPOUT_DURATIONS, type TopoutDurations, type TopoutPhase, type V3 } from './Skeleton';
import { ClimberDotView, ClimberSolidView } from './ClimberViews';

export type ClimberStyle = 'dots' | 'solid';

/**
 * Visual climber. Pure rendering: all state comes from ClimbSim via setPose(). Owns one pure
 * Skeleton (fixed bones, IK, easing, falls) and two views that read it: solid and dots.
 */
export class ClimberRig {
  readonly group = new THREE.Group();
  readonly skeleton = new Skeleton();
  private solid: ClimberSolidView;
  private dots: ClimberDotView;
  private style: ClimberStyle = 'dots';
  private hasPose = false;

  constructor(dotStyle: DotStyle, viewport: ViewportUniform, private reducedMotion = false) {
    this.solid = new ClimberSolidView(this.skeleton);
    this.dots = new ClimberDotView(this.skeleton, dotStyle.climberCount, dotStyle.climberColor, dotStyle.climberSize, viewport);
    this.group.add(this.solid.group, this.dots.points);
    this.group.visible = false;
    this.setStyle('dots');
  }

  get dotCount(): number {
    return this.dots.dots.count;
  }

  setStyle(style: ClimberStyle): void {
    this.style = style;
    this.solid.group.visible = style === 'solid';
    this.dots.points.visible = style === 'dots';
  }

  /** Latest sim pose: torso frame (sim.bodyFrame()) and attached hold positions (LH, RH, LF, RF). */
  setPose(frame: BodyFrame, limbs: Vec3[]): void {
    if (this.reducedMotion) this.skeleton.snap();
    this.skeleton.setTarget(frame, limbs);
    this.hasPose = true;
    this.group.visible = true;
    this.redraw();
  }

  snap(): void {
    this.skeleton.snap();
  }

  /** Dyno arc for the move just set with setPose (skipped under reduced motion: the pose snaps). */
  hop(): void {
    if (!this.reducedMotion) this.skeleton.startHop();
  }

  /**
   * Topout celebration: mantle onto `summit`, stand facing `facing` with the arms up, hold until snap().
   * Under reduced motion the figure jumps straight to the standing pose.
   */
  topout(summit: V3, facing: V3, durations: TopoutDurations = TOPOUT_DURATIONS): void {
    this.skeleton.startTopout(summit, facing, durations, this.reducedMotion);
    this.redraw();
  }

  get topoutPhase(): TopoutPhase | null {
    return this.skeleton.topoutPhase;
  }

  /** Rigid fall from the current pose (callers skip this under prefers-reduced-motion). */
  fall(): void {
    this.skeleton.startFall(0);
  }

  /** Call every frame; eases the skeleton toward the latest pose. */
  update(dt: number): void {
    if (!this.hasPose) return;
    this.skeleton.update(dt);
    this.redraw();
  }

  private redraw(): void {
    if (this.style === 'solid') this.solid.update();
    else this.dots.update();
  }

  dispose(): void {
    this.solid.dispose();
    this.dots.dispose();
  }
}
