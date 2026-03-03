package com.adamai.controller;

import net.minecraft.client.Minecraft;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.world.level.block.state.BlockState;

/**
 * Scan for and mine N blocks of a given type.
 * Delegates each block to a MineBlockTask.
 */
public class MineTypeTask extends HighLevelTask {

    private static final int SCAN_RADIUS_H = 32;
    private static final int SCAN_RADIUS_V = 10;
    private static final int MAX_SCAN_FAILURES = 3;

    private final String blockType;
    private final int targetCount;
    private int minedCount = 0;
    private int scanFailures = 0;
    private MineBlockTask currentSubTask;

    public MineTypeTask(String blockType, int count) {
        this.blockType = blockType.toLowerCase();
        this.targetCount = count;
    }

    @Override
    public void init(Minecraft mc) {
        super.init(mc);
        startNextBlock(mc);
    }

    @Override
    public void tick(Minecraft mc) {
        tickCount++;
        if (mc.player == null) return;
        if (checkHealthCancel(mc)) {
            MineBlockTask.releaseAllKeys(mc);
            finishWithPartial();
            return;
        }

        if (currentSubTask == null) {
            // No active sub-task — try to start next
            startNextBlock(mc);
            if (currentSubTask == null) {
                // Still null — scan failed
                return;  // status already set by startNextBlock
            }
        }

        currentSubTask.tick(mc);

        if (currentSubTask.isDone()) {
            if (currentSubTask.getStatus() == Status.OK) {
                minedCount++;
                if (minedCount >= targetCount) {
                    status = Status.OK;
                    detail = String.format("mined %d %s", minedCount, blockType);
                    MineBlockTask.releaseAllKeys(mc);
                    return;
                }
                // Mine next block
                currentSubTask = null;
                scanFailures = 0;  // reset on success
            } else {
                // Sub-task failed — try another block
                scanFailures++;
                if (scanFailures >= MAX_SCAN_FAILURES) {
                    finishWithPartial();
                    MineBlockTask.releaseAllKeys(mc);
                    return;
                }
                currentSubTask = null;
            }
        }
    }

    private void startNextBlock(Minecraft mc) {
        if (mc.player == null || mc.level == null) {
            finishWithPartial();
            return;
        }

        BlockPos found = scanForBlock(mc);
        if (found == null) {
            scanFailures++;
            if (scanFailures >= MAX_SCAN_FAILURES) {
                finishWithPartial();
            }
            return;
        }

        currentSubTask = new MineBlockTask(found.getX(), found.getY(), found.getZ());
        currentSubTask.init(mc);
    }

    /**
     * Scan for the closest block matching the type within radius.
     * Matches exact name or partial (e.g., "log" matches "oak_log", "birch_log").
     */
    private BlockPos scanForBlock(Minecraft mc) {
        if (mc.level == null || mc.player == null) return null;

        LocalPlayer player = mc.player;
        BlockPos center = player.blockPosition();
        BlockPos bestPos = null;
        double bestDist = Double.MAX_VALUE;

        for (int dx = -SCAN_RADIUS_H; dx <= SCAN_RADIUS_H; dx++) {
            for (int dz = -SCAN_RADIUS_H; dz <= SCAN_RADIUS_H; dz++) {
                for (int dy = -SCAN_RADIUS_V; dy <= SCAN_RADIUS_V; dy++) {
                    BlockPos pos = center.offset(dx, dy, dz);
                    BlockState state = mc.level.getBlockState(pos);
                    if (state.isAir()) continue;

                    String name = BuiltInRegistries.BLOCK.getKey(state.getBlock()).getPath();
                    if (name.equals(blockType) || name.contains(blockType)) {
                        double dist = player.distanceToSqr(
                                pos.getX() + 0.5,
                                pos.getY() + 0.5,
                                pos.getZ() + 0.5
                        );
                        if (dist < bestDist) {
                            bestDist = dist;
                            bestPos = pos;
                        }
                    }
                }
            }
        }

        return bestPos;
    }

    private void finishWithPartial() {
        if (minedCount > 0) {
            status = Status.PARTIAL;
            detail = String.format("mined %d/%d %s (no more found nearby)", minedCount, targetCount, blockType);
        } else {
            status = Status.FAILED;
            detail = String.format("no %s found within %d blocks", blockType, SCAN_RADIUS_H);
        }
    }
}
