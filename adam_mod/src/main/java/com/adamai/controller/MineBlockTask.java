package com.adamai.controller;

import net.minecraft.client.Minecraft;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.state.BlockState;

/**
 * Mine a specific block at given coordinates.
 * State machine: APPROACH → FACE → MINE → OK/FAILED
 */
public class MineBlockTask extends HighLevelTask {

    private static final int MINE_TIMEOUT_TICKS = 400;  // 20 seconds
    private static final double REACH_DISTANCE = 4.0;
    private static final int REFACE_INTERVAL = 10;       // ticks

    private enum Phase { APPROACH, FACE, MINE }

    private final BlockPos targetPos;
    private Phase phase = Phase.APPROACH;
    private GotoTask approachTask;
    private int mineTicks = 0;

    public MineBlockTask(int x, int y, int z) {
        this.targetPos = new BlockPos(x, y, z);
    }

    @Override
    public void init(Minecraft mc) {
        super.init(mc);
        if (mc.player == null) return;

        double dist = mc.player.distanceToSqr(
                targetPos.getX() + 0.5,
                targetPos.getY() + 0.5,
                targetPos.getZ() + 0.5
        );

        if (dist <= REACH_DISTANCE * REACH_DISTANCE) {
            // Already in range, skip approach
            phase = Phase.FACE;
        } else {
            // Find a standable position adjacent to the block
            BlockPos standPos = findStandPosition(mc, targetPos);
            if (standPos != null) {
                approachTask = new GotoTask(
                        standPos.getX() + 0.5,
                        standPos.getY(),
                        standPos.getZ() + 0.5
                );
                approachTask.init(mc);
            } else {
                // Fall back: walk to block position directly
                approachTask = new GotoTask(
                        targetPos.getX() + 0.5,
                        targetPos.getY(),
                        targetPos.getZ() + 0.5
                );
                approachTask.init(mc);
            }
        }
    }

    @Override
    public void tick(Minecraft mc) {
        tickCount++;
        if (mc.player == null) return;
        if (checkHealthCancel(mc)) {
            releaseAllKeys(mc);
            return;
        }

        // Check if target block is already air (broken)
        if (mc.level != null && mc.level.getBlockState(targetPos).isAir()) {
            status = Status.OK;
            detail = "block mined";
            releaseAllKeys(mc);
            return;
        }

        switch (phase) {
            case APPROACH -> tickApproach(mc);
            case FACE -> tickFace(mc);
            case MINE -> tickMine(mc);
        }
    }

    private void tickApproach(Minecraft mc) {
        if (approachTask == null) {
            phase = Phase.FACE;
            return;
        }

        approachTask.tick(mc);

        if (approachTask.isDone()) {
            if (approachTask.getStatus() == Status.OK) {
                phase = Phase.FACE;
            } else {
                // Check if we're close enough to mine anyway
                double dist = mc.player.distanceToSqr(
                        targetPos.getX() + 0.5,
                        targetPos.getY() + 0.5,
                        targetPos.getZ() + 0.5
                );
                if (dist <= (REACH_DISTANCE + 1) * (REACH_DISTANCE + 1)) {
                    phase = Phase.FACE;
                } else {
                    status = Status.FAILED;
                    detail = "could not reach block: " + approachTask.getDetail();
                }
            }
        }
    }

    private void tickFace(Minecraft mc) {
        faceBlock(mc.player, targetPos);
        phase = Phase.MINE;
        mineTicks = 0;
    }

    private void tickMine(Minecraft mc) {
        mineTicks++;

        // Re-face periodically for precision
        if (mineTicks % REFACE_INTERVAL == 0) {
            faceBlock(mc.player, targetPos);
        }

        // Hold attack
        mc.options.keyAttack.setDown(true);

        // Check if broken
        if (mc.level != null && mc.level.getBlockState(targetPos).isAir()) {
            status = Status.OK;
            detail = "block mined";
            releaseAllKeys(mc);
            return;
        }

        // Timeout
        if (mineTicks > MINE_TIMEOUT_TICKS) {
            status = Status.FAILED;
            detail = "mine timeout (wrong tool or unbreakable)";
            releaseAllKeys(mc);
        }
    }

    /**
     * Find a standable position adjacent to the target block.
     * Checks 4 horizontal directions at 3 Y levels.
     */
    private BlockPos findStandPosition(Minecraft mc, BlockPos target) {
        if (mc.level == null) return null;

        int[][] offsets = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
        for (int dy = 0; dy >= -2; dy--) {
            for (int[] off : offsets) {
                BlockPos candidate = target.offset(off[0], dy, off[1]);
                if (isStandable(mc, candidate)) {
                    return candidate;
                }
            }
        }
        return null;
    }

    /**
     * Check if a position is standable: air at feet, air at head, solid ground below.
     */
    private boolean isStandable(Minecraft mc, BlockPos pos) {
        if (mc.level == null) return false;
        BlockState feet = mc.level.getBlockState(pos);
        BlockState head = mc.level.getBlockState(pos.above());
        BlockState ground = mc.level.getBlockState(pos.below());
        return feet.isAir() && head.isAir() && ground.isSolidRender();
    }

    /**
     * Face toward the center of a block. Sets both yaw and pitch.
     */
    public static void faceBlock(LocalPlayer player, BlockPos pos) {
        double dx = (pos.getX() + 0.5) - player.getX();
        double dy = (pos.getY() + 0.5) - (player.getY() + player.getEyeHeight());
        double dz = (pos.getZ() + 0.5) - player.getZ();
        double horizontalDist = Math.sqrt(dx * dx + dz * dz);

        float yaw = (float) Math.toDegrees(Math.atan2(-dx, dz));
        float pitch = (float) -Math.toDegrees(Math.atan2(dy, horizontalDist));

        player.setYRot(yaw);
        player.setXRot(pitch);
    }

    /**
     * Release ALL keys (movement + attack + use).
     */
    public static void releaseAllKeys(Minecraft mc) {
        mc.options.keyUp.setDown(false);
        mc.options.keyDown.setDown(false);
        mc.options.keyLeft.setDown(false);
        mc.options.keyRight.setDown(false);
        mc.options.keyJump.setDown(false);
        mc.options.keyShift.setDown(false);
        mc.options.keySprint.setDown(false);
        mc.options.keyAttack.setDown(false);
        mc.options.keyUse.setDown(false);
    }
}
