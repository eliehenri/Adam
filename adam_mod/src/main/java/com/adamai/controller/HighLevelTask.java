package com.adamai.controller;

import net.minecraft.client.Minecraft;

/**
 * Abstract base class for tick-based high-level tasks.
 * Subclasses implement tick() to advance their state machine each game tick (~50ms).
 */
public abstract class HighLevelTask {

    public enum Status {
        RUNNING, OK, PARTIAL, FAILED
    }

    protected static final float DAMAGE_CANCEL_THRESHOLD = 4.0f;

    protected Status status = Status.RUNNING;
    protected String detail = "";
    protected float startHealth;
    protected int tickCount = 0;

    /**
     * Called once on the game thread before ticking begins.
     */
    public void init(Minecraft mc) {
        if (mc.player != null) {
            startHealth = mc.player.getHealth();
        }
    }

    /**
     * Called every ~50ms on the game thread. Advance the state machine.
     */
    public abstract void tick(Minecraft mc);

    /**
     * Check if the player has taken too much damage; auto-cancel if so.
     * Returns true if the task was cancelled.
     */
    protected boolean checkHealthCancel(Minecraft mc) {
        if (mc.player == null || mc.player.isDeadOrDying()) {
            status = Status.FAILED;
            detail = "player died";
            return true;
        }
        float damage = startHealth - mc.player.getHealth();
        if (damage >= DAMAGE_CANCEL_THRESHOLD) {
            status = Status.FAILED;
            detail = String.format("took %.1f damage, aborting", damage);
            return true;
        }
        return false;
    }

    public boolean isDone() {
        return status != Status.RUNNING;
    }

    public Status getStatus() {
        return status;
    }

    public String getDetail() {
        return detail;
    }

    public void cancel() {
        if (status == Status.RUNNING) {
            status = Status.FAILED;
            detail = "cancelled";
        }
    }
}
