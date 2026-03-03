package com.adamai.controller;

import net.fabricmc.api.ClientModInitializer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class AdamControllerMod implements ClientModInitializer {
    public static final Logger LOGGER = LoggerFactory.getLogger("adam-controller");

    @Override
    public void onInitializeClient() {
        LOGGER.info("[AdamAI] Starting Adam Controller HTTP server on port 8765");
        ActionServer server = new ActionServer(8765);
        try {
            server.start();
        } catch (Exception e) {
            LOGGER.error("[AdamAI] Failed to start HTTP server", e);
        }
    }
}
