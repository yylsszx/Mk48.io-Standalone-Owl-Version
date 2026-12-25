// SPDX-FileCopyrightText: 2021 Softbear, Inc.
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Native multiplayer server binary: serves the prebuilt client and hosts websocket arenas.

#![feature(async_closure)]

use common::entity::EntityType;
use server::noise;
use server::server::Server;

fn main() {
    unsafe {
        noise::init();

        for typ in EntityType::iter() {
            rustrict::add_word(typ.as_str(), rustrict::Type::SAFE);
        }
    }

    game_server::entry_point::entry_point::<Server>(
        minicdn::release_include_mini_cdn!("../../client/dist/"),
        true,
    );
}
