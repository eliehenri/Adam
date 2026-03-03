package com.adamai.controller;

import net.minecraft.client.Minecraft;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.state.BlockState;

/**
 * Navigate to target coordinates using face-and-walk.
 * State machine: FACE_TARGET → WALK → UNSTICK → (retry)
 */
public class GotoTask extends HighLevelTask {

    private static final int TIMEOUT_TICKS = 600;       // 30 seconds
    private static final double ARRIVAL_DIST = 1.5;
    private static final double SPRINT_DIST = 6.0;
    private static final int STUCK_CHECK_INTERVAL = 20;  // ticks
    private static final double STUCK_THRESHOLD = 0.1;
    private static final int UNSTICK_DURATION = 15;       // ticks of strafe
    private static final int MAX_UNSTICK_ATTEMPTS = 4;

    private enum Phase { WALK, UNSTICK }

    private final double targetX, targetY, targetZ;
    private Phase phase = Phase.WALK;
    private double lastCheckX, lastCheckY, lastCheckZ;
    private int unstickAttempts = 0;
    private int unstickTicks = 0;
    private boolean strafeRight = false;

    public GotoTask(double x, double y, double z) {
        this.targetX = x;
        this.targetY = y;
        this.targetZ = z;
    }

    @Override
    public void init(Minecraft mc) {
        super.init(mc);
        if (mc.player != null) {
            lastCheckX = mc.player.getX();
            lastCheckY = mc.player.getY();
            lastCheckZ = mc.player.getZ();
        }
    }

    @Override
    public void tick(Minecraft mc) {
        tickCount++;
        if (mc.player == null) return;
        if (checkHealthCancel(mc)) {
            releaseMovement(mc);
            return;
        }

        LocalPlayer player = mc.player;
        double dx = targetX - player.getX();
        double dz = targetZ - player.getZ();
        double horizontalDist = Math.sqrt(dx * dx + dz * dz);

        // Arrival check
        if (horizontalDist < ARRIVAL_DIST) {
            status = Status.OK;
            detail = String.format("arrived at %.0f %.0f %.0f", targetX, targetY, targetZ);
            releaseMovement(mc);
            return;
        }

        // Timeout check
        if (tickCount > TIMEOUT_TICKS) {
            status = Status.FAILED;
            detail = String.format("timeout after 30s, %.1f blocks away", horizontalDist);
            releaseMovement(mc);
            return;
        }

        if (phase == Phase.UNSTICK) {
            tickUnstick(mc);
            return;
        }

        // --- WALK phase ---
        // Face target (continuous yaw correction)
        float yaw = (float) Math.toDegrees(Math.atan2(-dx, dz));
        player.setYRot(yaw);

        // Move forward
        mc.options.keyUp.setDown(true);

        // Sprint if far
        mc.options.keySprint.setDown(horizontalDist > SPRINT_DIST);

        // Jump over obstacles
        if (isBlockedAhead(mc, player)) {
            mc.options.keyJump.setDown(true);
        } else {
            mc.options.keyJump.setDown(false);
        }

        // Stuck detection every STUCK_CHECK_INTERVAL ticks
        if (tickCount % STUCK_CHECK_INTERVAL == 0) {
            double moved = Math.sqrt(
                    Math.pow(player.getX() - lastCheckX, 2) +
                    Math.pow(player.getZ() - lastCheckZ, 2)
            );
            lastCheckX = player.getX();
            lastCheckY = player.getY();
            lastCheckZ = player.getZ();

            if (moved < STUCK_THRESHOLD) {
                unstickAttempts++;
                if (unstickAttempts > MAX_UNSTICK_ATTEMPTS) {
                    status = Status.FAILED;
                    detail = String.format("stuck after %d attempts, %.1f blocks away", unstickAttempts, horizontalDist);
                    releaseMovement(mc);
                    return;
                }
                // Enter unstick phase
                phase = Phase.UNSTICK;
                unstickTicks = 0;
                strafeRight = !strafeRight; // alternate direction
                releaseMovement(mc);
            }
        }
    }

    private void tickUnstick(Minecraft mc) {
        unstickTicks++;
        if (unstickTicks > UNSTICK_DURATION) {
            // Return to walk phase
            phase = Phase.WALK;
            releaseMovement(mc);
            return;
        }

        // Strafe + jump to try to get around obstacle
        mc.options.keyUp.setDown(true);
        mc.options.keyJump.setDown(true);
        if (strafeRight) {
            mc.options.keyRight.setDown(true);
            mc.options.keyLeft.setDown(false);
        } else {
            mc.options.keyLeft.setDown(true);
            mc.options.keyRight.setDown(false);
        }
    }

    private boolean isBlockedAhead(Minecraft mc, LocalPlayer player) {
        if (mc.level == null) return false;
        double yawRad = Math.toRadians(player.getYRot());
        double lookX = -Math.sin(yawRad);
        double lookZ = Math.cos(yawRad);
        BlockPos ahead = BlockPos.containing(
                player.getX() + lookX * 0.8,
                player.getY() + 1.0,  // chest height
                player.getZ() + lookZ * 0.8
        );
        BlockState state = mc.level.getBlockState(ahead);
        return state.isSolidRender();
    }

    private void releaseMovement(Minecraft mc) {
        mc.options.keyUp.setDown(false);
        mc.options.keyDown.setDown(false);
        mc.options.keyLeft.setDown(false);
        mc.options.keyRight.setDown(false);
        mc.options.keyJump.setDown(false);
        mc.options.keySprint.setDown(false);
    }
}
