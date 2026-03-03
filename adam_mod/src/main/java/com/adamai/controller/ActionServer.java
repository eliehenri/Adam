package com.adamai.controller;

import com.google.gson.JsonArray;
import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Options;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.crafting.*;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.EntityHitResult;
import net.minecraft.world.phys.HitResult;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Supplier;

public class ActionServer {

    private static final float LOOK_DEGREES_PER_UNIT = 30f;
    private final int port;
    private volatile HighLevelTask activeTask = null;

    public ActionServer(int port) {
        this.port = port;
    }

    public void start() throws IOException {
        HttpServer server = HttpServer.create(new InetSocketAddress("localhost", port), 10);
        server.createContext("/action", this::handleAction);
        server.createContext("/status", this::handleStatus);
        server.createContext("/nearby_blocks", this::handleNearbyBlocks);
        server.createContext("/cancel", this::handleCancel);
        server.createContext("/craft", this::handleCraft);
        server.setExecutor(Executors.newCachedThreadPool());
        server.start();
        AdamControllerMod.LOGGER.info("[AdamAI] HTTP server on http://localhost:{}", port);
    }

    // -------------------------------------------------------------------------
    // Full game-state builder (MUST run on the game thread)
    // -------------------------------------------------------------------------

    private JsonObject buildStatusJson() {
        Minecraft mc = Minecraft.getInstance();
        JsonObject root = new JsonObject();

        if (mc == null || mc.player == null) {
            root.addProperty("status", "loading");
            return root;
        }

        LocalPlayer player = mc.player;
        root.addProperty("status", "in_game");

        // --- Vitals ---
        root.addProperty("health", round2(player.getHealth()));
        root.addProperty("max_health", round2(player.getMaxHealth()));
        root.addProperty("food_level", player.getFoodData().getFoodLevel());
        root.addProperty("saturation", round2(player.getFoodData().getSaturationLevel()));
        root.addProperty("xp_level", player.experienceLevel);
        root.addProperty("xp_progress", round2(player.experienceProgress));

        // --- Position ---
        root.addProperty("x", round2(player.getX()));
        root.addProperty("y", round2(player.getY()));
        root.addProperty("z", round2(player.getZ()));

        // --- Orientation ---
        root.addProperty("yaw", round2(player.getYRot()));
        root.addProperty("pitch", round2(player.getXRot()));

        // --- Inventory (36 main slots) ---
        JsonArray inventory = new JsonArray();
        for (int i = 0; i < 36; i++) {
            inventory.add(itemStackToJson(player.getInventory().getItem(i)));
        }
        root.add("inventory", inventory);

        // --- Armor (slots 36-39: feet=0, legs=1, chest=2, head=3) ---
        JsonArray armor = new JsonArray();
        for (int i = 0; i < 4; i++) {
            armor.add(itemStackToJson(player.getInventory().getItem(36 + i)));
        }
        root.add("armor", armor);

        // --- Offhand (slot 40) ---
        root.add("offhand", itemStackToJson(player.getInventory().getItem(40)));

        // --- Selected slot (private field, use reflection) ---
        int selectedSlot = 0;
        try {
            var inv = player.getInventory();
            var f = inv.getClass().getDeclaredField("selected");
            f.setAccessible(true);
            selectedSlot = f.getInt(inv);
        } catch (Exception ignored) {}
        root.addProperty("selected_slot", selectedSlot);

        // --- Targeted block ---
        if (mc.hitResult instanceof BlockHitResult bhr
                && mc.hitResult.getType() == HitResult.Type.BLOCK) {
            BlockPos pos = bhr.getBlockPos();
            BlockState state = mc.level.getBlockState(pos);
            JsonObject target = new JsonObject();
            target.addProperty("block", blockName(state));
            target.addProperty("x", pos.getX());
            target.addProperty("y", pos.getY());
            target.addProperty("z", pos.getZ());
            root.add("targeted_block", target);
        } else {
            root.add("targeted_block", JsonNull.INSTANCE);
        }

        // --- Targeted entity ---
        if (mc.crosshairPickEntity instanceof Entity targetEntity) {
            JsonObject target = new JsonObject();
            target.addProperty("type", entityTypeName(targetEntity));
            target.addProperty("name", targetEntity.getName().getString());
            if (targetEntity instanceof LivingEntity le) {
                target.addProperty("health", round2(le.getHealth()));
            }
            target.addProperty("distance", round2(player.distanceTo(targetEntity)));
            root.add("targeted_entity", target);
        } else {
            root.add("targeted_entity", JsonNull.INSTANCE);
        }

        // --- Nearby entities (up to 20, within 16 blocks) ---
        if (mc.level != null) {
            AABB searchBox = player.getBoundingBox().inflate(16.0);
            List<Entity> nearby = mc.level.getEntities(player, searchBox);
            nearby.sort((a, b) -> Double.compare(player.distanceTo(a), player.distanceTo(b)));

            JsonArray nearbyArr = new JsonArray();
            int count = 0;
            for (Entity e : nearby) {
                if (count >= 20) break;
                JsonObject ent = new JsonObject();
                ent.addProperty("type", entityTypeName(e));
                ent.addProperty("distance", round2(player.distanceTo(e)));
                ent.addProperty("x", round2(e.getX()));
                ent.addProperty("y", round2(e.getY()));
                ent.addProperty("z", round2(e.getZ()));
                if (e instanceof LivingEntity le) {
                    ent.addProperty("health", round2(le.getHealth()));
                }
                nearbyArr.add(ent);
                count++;
            }
            root.add("nearby_entities", nearbyArr);
        }

        // --- World ---
        if (mc.level != null) {
            JsonObject world = new JsonObject();
            world.addProperty("game_time", mc.level.getGameTime());
            world.addProperty("day_time", mc.level.getDayTime() % 24000);

            String biome = "unknown";
            var biomeKey = mc.level.getBiome(player.blockPosition()).unwrapKey();
            if (biomeKey.isPresent()) {
                // Extract biome name from ResourceKey.toString()
                String full = biomeKey.get().toString();
                int lastColon = full.lastIndexOf(':');
                if (lastColon >= 0) {
                    biome = full.substring(lastColon + 1).replace("]", "").trim();
                }
            }
            world.addProperty("biome", biome);
            world.addProperty("raining", mc.level.isRaining());
            world.addProperty("thundering", mc.level.isThundering());
            root.add("world", world);
        }

        return root;
    }

    // -------------------------------------------------------------------------
    // Nearby blocks scanner (MUST run on game thread)
    // -------------------------------------------------------------------------

    private static final Set<String> INTERESTING_BLOCKS = Set.of(
            "crafting_table", "furnace", "chest", "trapped_chest",
            "water", "lava", "bookshelf", "enchanting_table", "anvil"
    );

    private static boolean isInteresting(String name) {
        if (INTERESTING_BLOCKS.contains(name)) return true;
        return name.contains("_log") || name.contains("_ore") || name.contains("_leaves")
                || name.contains("_wood") || name.contains("_planks");
    }

    private JsonObject buildNearbyBlocksJson() {
        Minecraft mc = Minecraft.getInstance();
        JsonObject root = new JsonObject();

        if (mc == null || mc.player == null || mc.level == null) {
            root.addProperty("status", "loading");
            return root;
        }

        LocalPlayer player = mc.player;
        BlockPos center = player.blockPosition();
        Map<String, Integer> counts = new HashMap<>();
        List<JsonObject> interesting = new ArrayList<>();

        for (int dx = -5; dx <= 5; dx++) {
            for (int dy = -3; dy <= 3; dy++) {
                for (int dz = -5; dz <= 5; dz++) {
                    BlockPos pos = center.offset(dx, dy, dz);
                    BlockState state = mc.level.getBlockState(pos);
                    String name = blockName(state);
                    if (name.equals("air") || name.equals("cave_air") || name.equals("void_air")) {
                        continue;
                    }
                    counts.merge(name, 1, Integer::sum);
                    if (isInteresting(name)) {
                        JsonObject entry = new JsonObject();
                        entry.addProperty("block", name);
                        entry.addProperty("dx", dx);
                        entry.addProperty("dy", dy);
                        entry.addProperty("dz", dz);
                        interesting.add(entry);
                    }
                }
            }
        }

        // Block counts
        JsonObject blocksObj = new JsonObject();
        counts.entrySet().stream()
                .sorted((a, b) -> b.getValue() - a.getValue())
                .forEach(e -> blocksObj.addProperty(e.getKey(), e.getValue()));
        root.add("blocks", blocksObj);

        // Closest interesting blocks (sorted by distance, max 10)
        interesting.sort((a, b) -> {
            double da = Math.sqrt(a.get("dx").getAsInt() * a.get("dx").getAsInt()
                    + a.get("dy").getAsInt() * a.get("dy").getAsInt()
                    + a.get("dz").getAsInt() * a.get("dz").getAsInt());
            double db = Math.sqrt(b.get("dx").getAsInt() * b.get("dx").getAsInt()
                    + b.get("dy").getAsInt() * b.get("dy").getAsInt()
                    + b.get("dz").getAsInt() * b.get("dz").getAsInt());
            return Double.compare(da, db);
        });
        JsonArray closestArr = new JsonArray();
        for (int i = 0; i < Math.min(10, interesting.size()); i++) {
            closestArr.add(interesting.get(i));
        }
        root.add("closest", closestArr);
        root.addProperty("status", "ok");

        return root;
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    private JsonObject itemStackToJson(ItemStack stack) {
        JsonObject obj = new JsonObject();
        if (stack.isEmpty()) {
            obj.addProperty("item", "empty");
            obj.addProperty("count", 0);
            return obj;
        }
        obj.addProperty("item", itemName(stack));
        obj.addProperty("count", stack.getCount());
        if (stack.isDamageableItem()) {
            obj.addProperty("durability", stack.getMaxDamage() - stack.getDamageValue());
            obj.addProperty("max_durability", stack.getMaxDamage());
        }
        return obj;
    }

    private String itemName(ItemStack stack) {
        return BuiltInRegistries.ITEM.getKey(stack.getItem()).getPath();
    }

    private String blockName(BlockState state) {
        return BuiltInRegistries.BLOCK.getKey(state.getBlock()).getPath();
    }

    private String entityTypeName(Entity entity) {
        return BuiltInRegistries.ENTITY_TYPE.getKey(entity.getType()).getPath();
    }

    private double round2(double value) {
        return Math.round(value * 100.0) / 100.0;
    }

    private double round2(float value) {
        return Math.round(value * 100.0) / 100.0;
    }

    // -------------------------------------------------------------------------
    // Thread helpers
    // -------------------------------------------------------------------------

    /**
     * Submit a runnable to the main game thread via Minecraft's own executor,
     * then block until it completes.
     */
    private void runOnGameThread(Runnable task) throws InterruptedException {
        Minecraft mc = Minecraft.getInstance();
        if (mc == null) return;
        CountDownLatch latch = new CountDownLatch(1);
        mc.execute(() -> {
            try { task.run(); } finally { latch.countDown(); }
        });
        latch.await(5, TimeUnit.SECONDS);
    }

    /**
     * Submit a supplier to the game thread and return its result.
     */
    private <T> T runOnGameThreadGet(Supplier<T> task) throws InterruptedException {
        Minecraft mc = Minecraft.getInstance();
        if (mc == null) return null;
        AtomicReference<T> ref = new AtomicReference<>();
        CountDownLatch latch = new CountDownLatch(1);
        mc.execute(() -> {
            try { ref.set(task.get()); } finally { latch.countDown(); }
        });
        latch.await(5, TimeUnit.SECONDS);
        return ref.get();
    }

    // -------------------------------------------------------------------------
    // HTTP handlers
    // -------------------------------------------------------------------------

    private void handleAction(HttpExchange ex) throws IOException {
        if (!"POST".equalsIgnoreCase(ex.getRequestMethod())) {
            respond(ex, 405, "{\"error\":\"POST required\"}");
            return;
        }
        try {
            String body     = new String(ex.getRequestBody().readAllBytes());
            JsonObject json = JsonParser.parseString(body).getAsJsonObject();
            String action   = json.has("action")   ? json.get("action").getAsString().toUpperCase() : "WAIT";
            double duration = json.has("duration") ? json.get("duration").getAsDouble() : 0.5;

            JsonObject response;

            switch (action) {
                case "GOTO" -> {
                    double x = json.get("x").getAsDouble();
                    double y = json.get("y").getAsDouble();
                    double z = json.get("z").getAsDouble();
                    response = executeTickTask(new GotoTask(x, y, z));
                }
                case "MINE_BLOCK" -> {
                    int x = json.get("x").getAsInt();
                    int y = json.get("y").getAsInt();
                    int z = json.get("z").getAsInt();
                    response = executeTickTask(new MineBlockTask(x, y, z));
                }
                case "MINE_TYPE" -> {
                    String blockType = json.get("block_type").getAsString();
                    int count = json.has("count") ? json.get("count").getAsInt() : 1;
                    response = executeTickTask(new MineTypeTask(blockType, count));
                }
                default -> {
                    // Low-level actions (unchanged)
                    executeAction(action, duration);
                    response = runOnGameThreadGet(this::buildStatusJson);
                    if (response == null) response = new JsonObject();
                    response.addProperty("action", action);
                    response.addProperty("action_status", "ok");
                }
            }

            respond(ex, 200, response.toString());
        } catch (Exception e) {
            AdamControllerMod.LOGGER.error("[AdamAI] Action error", e);
            respond(ex, 500, "{\"error\":\"" + e.getMessage() + "\"}");
        }
    }

    private void handleCancel(HttpExchange ex) throws IOException {
        try {
            HighLevelTask task = this.activeTask;
            if (task != null) {
                task.cancel();
                respond(ex, 200, "{\"status\":\"cancelled\"}");
            } else {
                respond(ex, 200, "{\"status\":\"no_active_task\"}");
            }
        } catch (Exception e) {
            respond(ex, 500, "{\"error\":\"" + e.getMessage() + "\"}");
        }
    }

    private void handleStatus(HttpExchange ex) throws IOException {
        try {
            JsonObject status = runOnGameThreadGet(this::buildStatusJson);
            if (status == null) {
                respond(ex, 200, "{\"status\":\"loading\"}");
            } else {
                respond(ex, 200, status.toString());
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            respond(ex, 500, "{\"error\":\"interrupted\"}");
        }
    }

    private void handleNearbyBlocks(HttpExchange ex) throws IOException {
        try {
            JsonObject result = runOnGameThreadGet(this::buildNearbyBlocksJson);
            if (result == null) {
                respond(ex, 200, "{\"status\":\"loading\"}");
            } else {
                respond(ex, 200, result.toString());
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            respond(ex, 500, "{\"error\":\"interrupted\"}");
        }
    }

    // -------------------------------------------------------------------------
    // High-level tick-based task execution
    // -------------------------------------------------------------------------

    /**
     * Execute a tick-based task. Blocks the HTTP thread until the task completes.
     * Ticks are dispatched to the game thread at ~20 ticks/second.
     */
    private JsonObject executeTickTask(HighLevelTask task) throws InterruptedException {
        this.activeTask = task;
        try {
            runOnGameThread(() -> task.init(Minecraft.getInstance()));

            while (!task.isDone()) {
                runOnGameThread(() -> task.tick(Minecraft.getInstance()));
                Thread.sleep(50);  // ~20 ticks/s
            }

            return buildTaskResult(task);
        } finally {
            this.activeTask = null;
            runOnGameThread(() -> MineBlockTask.releaseAllKeys(Minecraft.getInstance()));
        }
    }

    /**
     * Build the JSON response for a completed high-level task.
     * Includes full game state + action_status + action_detail.
     */
    private JsonObject buildTaskResult(HighLevelTask task) throws InterruptedException {
        JsonObject response = runOnGameThreadGet(this::buildStatusJson);
        if (response == null) response = new JsonObject();
        response.addProperty("action_status", task.getStatus().name().toLowerCase());
        response.addProperty("action_detail", task.getDetail());
        return response;
    }

    // -------------------------------------------------------------------------
    // Action execution (low-level key-press actions)
    // -------------------------------------------------------------------------

    /**
     * Execute an action. Called from HTTP thread.
     * Game-thread tasks are submitted via Minecraft.execute() and awaited.
     */
    private void executeAction(String action, double duration) throws InterruptedException {
        long durationMs = (long)(duration * 1000);

        if (action.equals("WAIT")) {
            Thread.sleep(durationMs);
            return;
        }

        // LOOK: immediate rotation
        if (action.startsWith("LOOK_")) {
            float degrees = (float)(duration * LOOK_DEGREES_PER_UNIT);
            runOnGameThread(() -> {
                Minecraft mc = Minecraft.getInstance();
                if (mc.player == null) return;
                switch (action) {
                    case "LOOK_LEFT"  -> mc.player.setYRot(mc.player.getYRot() - degrees);
                    case "LOOK_RIGHT" -> mc.player.setYRot(mc.player.getYRot() + degrees);
                    case "LOOK_UP"    -> mc.player.setXRot(Math.max(-90f, mc.player.getXRot() - degrees));
                    case "LOOK_DOWN"  -> mc.player.setXRot(Math.min( 90f, mc.player.getXRot() + degrees));
                }
            });
            return;
        }

        // HOTBAR: directly set the selected inventory slot via reflection
        if (action.startsWith("HOTBAR_")) {
            int slot = Integer.parseInt(action.replace("HOTBAR_", "")) - 1;
            runOnGameThread(() -> {
                Minecraft mc = Minecraft.getInstance();
                if (mc.player == null) return;
                try {
                    var inv = mc.player.getInventory();
                    var f = inv.getClass().getDeclaredField("selected");
                    f.setAccessible(true);
                    f.setInt(inv, slot);
                } catch (Exception e) {
                    AdamControllerMod.LOGGER.warn("[AdamAI] Hotbar slot error: {}", e.getMessage());
                }
            });
            return;
        }

        // INVENTORY toggle
        if (action.equals("INVENTORY")) {
            runOnGameThread(() -> {
                Minecraft mc = Minecraft.getInstance();
                if (mc.player == null) return;
                if (mc.screen != null) mc.setScreen(null);
                else mc.options.keyInventory.setDown(true);
            });
            Thread.sleep(100);
            runOnGameThread(() -> Minecraft.getInstance().options.keyInventory.setDown(false));
            return;
        }

        // ESCAPE
        if (action.equals("ESCAPE")) {
            runOnGameThread(() -> {
                Minecraft mc = Minecraft.getInstance();
                if (mc.screen != null) mc.setScreen(null);
            });
            return;
        }

        // RESPAWN: trigger player respawn after death
        if (action.equals("RESPAWN")) {
            runOnGameThread(() -> {
                Minecraft mc = Minecraft.getInstance();
                if (mc.player != null) {
                    mc.player.respawn();
                }
            });
            return;
        }

        // JUMP_PLACE: jump and right-click simultaneously (for pillar-up)
        if (action.equals("JUMP_PLACE")) {
            runOnGameThread(() -> {
                Minecraft mc = Minecraft.getInstance();
                if (mc == null) return;
                mc.options.keyJump.setDown(true);
                mc.options.keyUse.setDown(true);
            });
            Thread.sleep(300);
            runOnGameThread(() -> {
                Minecraft mc = Minecraft.getInstance();
                if (mc == null) return;
                mc.options.keyJump.setDown(false);
                mc.options.keyUse.setDown(false);
            });
            Thread.sleep(200);  // small cooldown before next action
            return;
        }

        // Hold: press → wait duration → release
        runOnGameThread(() -> setKeyDown(action, true));
        Thread.sleep(durationMs);
        runOnGameThread(() -> setKeyDown(action, false));
    }

    private void setKeyDown(String action, boolean down) {
        Minecraft mc = Minecraft.getInstance();
        if (mc == null) return;
        Options o = mc.options;
        switch (action) {
            case "MOVE_FORWARD"  -> o.keyUp.setDown(down);
            case "MOVE_BACKWARD" -> o.keyDown.setDown(down);
            case "MOVE_LEFT"     -> o.keyLeft.setDown(down);
            case "MOVE_RIGHT"    -> o.keyRight.setDown(down);
            case "JUMP"          -> o.keyJump.setDown(down);
            case "SNEAK"         -> o.keyShift.setDown(down);
            case "SPRINT"        -> { o.keyUp.setDown(down); o.keySprint.setDown(down); }
            case "ATTACK"        -> o.keyAttack.setDown(down);
            case "USE"           -> o.keyUse.setDown(down);
            default -> AdamControllerMod.LOGGER.warn("[AdamAI] Unknown key action: {}", action);
        }
    }

    // -------------------------------------------------------------------------
    // Craft endpoint
    // -------------------------------------------------------------------------

    private void handleCraft(HttpExchange ex) throws IOException {
        if (!"POST".equalsIgnoreCase(ex.getRequestMethod())) {
            respond(ex, 405, "{\"error\":\"POST required\"}");
            return;
        }
        try {
            String body = new String(ex.getRequestBody().readAllBytes());
            JsonObject json = JsonParser.parseString(body).getAsJsonObject();
            String itemName = json.has("item") ? json.get("item").getAsString() : "";
            int count = json.has("count") ? json.get("count").getAsInt() : 1;

            if (itemName.isEmpty()) {
                respond(ex, 400, "{\"status\":\"failed\",\"detail\":\"missing item name\"}");
                return;
            }

            JsonObject result = runOnGameThreadGet(() -> executeCraft(itemName, count));
            if (result == null) {
                result = new JsonObject();
                result.addProperty("status", "failed");
                result.addProperty("detail", "game thread unavailable");
            }
            respond(ex, 200, result.toString());
        } catch (Exception e) {
            AdamControllerMod.LOGGER.error("[AdamAI] Craft error", e);
            respond(ex, 500, "{\"status\":\"failed\",\"detail\":\"" + e.getMessage() + "\"}");
        }
    }

    /**
     * Execute a craft operation on the game thread.
     * Uses MC 1.21.11 API: RecipeManager from IntegratedServer,
     * placementInfo().ingredients() for ingredient list,
     * result field via reflection for output item.
     */
    @SuppressWarnings("unchecked")
    private JsonObject executeCraft(String itemName, int requestedCount) {
        JsonObject result = new JsonObject();
        Minecraft mc = Minecraft.getInstance();

        if (mc == null || mc.player == null || mc.level == null) {
            result.addProperty("status", "failed");
            result.addProperty("detail", "not in game");
            return result;
        }

        LocalPlayer player = mc.player;

        // Get RecipeManager from the integrated server (singleplayer)
        var server = mc.getSingleplayerServer();
        if (server == null) {
            result.addProperty("status", "failed");
            result.addProperty("detail", "not singleplayer");
            return result;
        }
        var recipeManager = server.getRecipeManager();

        // Search all recipes for a crafting recipe that produces the target item
        RecipeHolder<CraftingRecipe> matchedRecipe = null;
        ItemStack matchedOutput = null;
        boolean needsTable = false;

        for (var holder : recipeManager.getRecipes()) {
            if (!(holder.value() instanceof CraftingRecipe)) continue;

            CraftingRecipe recipe = (CraftingRecipe) holder.value();

            // Access the 'result' field via reflection
            ItemStack outputStack = getRecipeResult(recipe);
            if (outputStack == null || outputStack.isEmpty()) continue;

            String outputName = BuiltInRegistries.ITEM.getKey(outputStack.getItem()).getPath();
            if (outputName.equals(itemName)) {
                matchedRecipe = (RecipeHolder<CraftingRecipe>) (RecipeHolder<?>) holder;
                matchedOutput = outputStack;

                // Shaped recipes wider/taller than 2 need a crafting table
                if (recipe instanceof ShapedRecipe shaped) {
                    if (shaped.getWidth() > 2 || shaped.getHeight() > 2) {
                        needsTable = true;
                    }
                }
                // ShapelessRecipe: count ingredients via placementInfo
                PlacementInfo pi = recipe.placementInfo();
                if (pi != null && pi.ingredients().size() > 4) {
                    needsTable = true;
                }
                break;
            }
        }

        if (matchedRecipe == null) {
            result.addProperty("status", "failed");
            result.addProperty("detail", "unknown_recipe");
            return result;
        }

        // Check crafting table proximity if needed
        if (needsTable) {
            BlockPos playerPos = player.blockPosition();
            boolean tableNearby = false;
            for (int dx = -4; dx <= 4 && !tableNearby; dx++) {
                for (int dy = -2; dy <= 2 && !tableNearby; dy++) {
                    for (int dz = -4; dz <= 4 && !tableNearby; dz++) {
                        BlockPos pos = playerPos.offset(dx, dy, dz);
                        if (blockName(mc.level.getBlockState(pos)).equals("crafting_table")) {
                            tableNearby = true;
                        }
                    }
                }
            }
            if (!tableNearby) {
                result.addProperty("status", "failed");
                result.addProperty("detail", "no_crafting_table");
                return result;
            }
        }

        // Get ingredients via placementInfo (List<Ingredient>, non-optional)
        CraftingRecipe recipe = matchedRecipe.value();
        PlacementInfo placementInfo = recipe.placementInfo();
        List<Ingredient> ingredients = placementInfo.ingredients();

        // Attempt to craft up to requestedCount times
        int crafted = 0;

        for (int attempt = 0; attempt < requestedCount; attempt++) {
            // Try to match each ingredient to an inventory item
            List<int[]> consumeSlots = new ArrayList<>();
            boolean[] usedSlots = new boolean[player.getInventory().getContainerSize()];
            boolean canCraft = true;

            for (Ingredient ingredient : ingredients) {
                boolean found = false;
                for (int i = 0; i < player.getInventory().getContainerSize(); i++) {
                    if (usedSlots[i]) continue;
                    ItemStack stack = player.getInventory().getItem(i);
                    if (!stack.isEmpty() && ingredient.test(stack)) {
                        consumeSlots.add(new int[]{i, 1});
                        usedSlots[i] = true;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    canCraft = false;
                    break;
                }
            }

            if (!canCraft) {
                if (crafted == 0) {
                    result.addProperty("status", "failed");
                    result.addProperty("detail", "missing_ingredients");
                    return result;
                }
                break;  // Partial success
            }

            // Consume ingredients
            for (int[] slotInfo : consumeSlots) {
                ItemStack stack = player.getInventory().getItem(slotInfo[0]);
                stack.shrink(slotInfo[1]);
                if (stack.isEmpty()) {
                    player.getInventory().setItem(slotInfo[0], ItemStack.EMPTY);
                }
            }

            // Give result item
            ItemStack resultItem = matchedOutput.copy();
            if (!player.getInventory().add(resultItem)) {
                player.drop(resultItem, false);
            }

            crafted += resultItem.getCount();
        }

        // Build response with updated inventory
        result.addProperty("status", "ok");
        result.addProperty("item", itemName);
        result.addProperty("count", crafted);
        result.addProperty("detail", "Crafted " + crafted + " " + itemName);

        JsonArray inventory = new JsonArray();
        for (int i = 0; i < 36; i++) {
            inventory.add(itemStackToJson(player.getInventory().getItem(i)));
        }
        result.add("inventory", inventory);

        return result;
    }

    /**
     * Extract the result ItemStack from a crafting recipe via reflection.
     * Both ShapedRecipe and ShapelessRecipe have a package-private 'result' field.
     */
    private ItemStack getRecipeResult(CraftingRecipe recipe) {
        try {
            var field = recipe.getClass().getDeclaredField("result");
            field.setAccessible(true);
            return (ItemStack) field.get(recipe);
        } catch (Exception e) {
            AdamControllerMod.LOGGER.warn("[AdamAI] Cannot read recipe result: {}", e.getMessage());
            return ItemStack.EMPTY;
        }
    }

    // -------------------------------------------------------------------------
    // HTTP utility
    // -------------------------------------------------------------------------

    private void respond(HttpExchange ex, int code, String body) throws IOException {
        byte[] bytes = body.getBytes();
        ex.getResponseHeaders().set("Content-Type", "application/json");
        ex.sendResponseHeaders(code, bytes.length);
        try (OutputStream os = ex.getResponseBody()) { os.write(bytes); }
    }
}
