use std::{collections::VecDeque, time::Duration};

use bevy::{
    color::palettes,
    pbr::wireframe::{Wireframe, WireframePlugin},
    prelude::*,
};
use bevy_egui::prelude::*;
use bevy_transform_interpolation::prelude::*;
use rand::{
    distr::{Distribution, StandardUniform},
    rng,
};

fn main() {
    App::new()
        .add_plugins((
            DefaultPlugins,
            WireframePlugin::default(),
            TransformInterpolationPlugin::interpolate_all(),
            EguiPlugin::default(),
        ))
        .insert_resource(ParticleVelocity(1.0))
        .insert_resource(ParticleCount(10))
        .init_resource::<ParticleGraphics>()
        .init_resource::<Measurements>()
        .add_systems(Startup, (spawn_container, spawn_camera))
        .add_systems(EguiPrimaryContextPass, (sim_props_ui, sim_measurements_ui))
        .add_systems(
            FixedUpdate,
            (
                sync_particle_count
                    .run_if(resource_changed::<ParticleCount>.or(resource_added::<ParticleCount>)),
                step_sim,
                clear_old_measurements,
            )
                .chain(),
        )
        .run();
}

#[derive(Resource)]
struct ParticleCount(usize);

#[derive(Resource)]
struct ParticleVelocity(f32);

#[derive(Component)]
struct Container;

impl Container {
    pub fn boundaries(scale: Vec3) -> [(Vec3, InfinitePlane3d); 6] {
        [
            (
                vec3(scale.x / 2.0, 0.0, 0.0),
                InfinitePlane3d::new(Dir3::NEG_X),
            ),
            (
                vec3(-scale.x / 2.0, 0.0, 0.0),
                InfinitePlane3d::new(Dir3::X),
            ),
            (
                vec3(0.0, scale.y / 2.0, 0.0),
                InfinitePlane3d::new(Dir3::NEG_Y),
            ),
            (
                vec3(0.0, -scale.y / 2.0, 0.0),
                InfinitePlane3d::new(Dir3::Y),
            ),
            (
                vec3(0.0, 0.0, scale.z / 2.0),
                InfinitePlane3d::new(Dir3::NEG_Z),
            ),
            (
                vec3(0.0, 0.0, -scale.z / 2.0),
                InfinitePlane3d::new(Dir3::Z),
            ),
        ]
    }
}

fn spawn_container(mut meshes: ResMut<Assets<Mesh>>, mut commands: Commands) {
    let mesh = meshes.add(Cuboid::from_length(1.0).mesh().build());
    commands.spawn((
        Container,
        Mesh3d(mesh),
        Wireframe,
        Transform::from_scale(vec3(2.3, 4.7, 3.0)),
    ));
}

fn spawn_camera(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(-5.0, 5.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

#[derive(Component)]
struct ParticleDirection(Dir3);

#[derive(Resource)]
struct ParticleGraphics {
    mesh: Handle<Mesh>,
    material: Handle<StandardMaterial>,
}

impl FromWorld for ParticleGraphics {
    fn from_world(world: &mut World) -> Self {
        Self {
            mesh: world
                .resource_mut::<Assets<Mesh>>()
                .add(Sphere::new(0.1).mesh().ico(3).unwrap()),
            material: world
                .resource_mut::<Assets<StandardMaterial>>()
                .add(StandardMaterial {
                    base_color: palettes::basic::RED.into(),
                    unlit: true,
                    ..default()
                }),
        }
    }
}

struct Hit {
    delta_momentum: f32,
    hit_time_offset: Duration,
}

#[derive(Resource, Default)]
struct Measurements {
    hits: VecDeque<Hit>,
}

fn sync_particle_count(
    count: Res<ParticleCount>,
    particles: Query<Entity, With<ParticleDirection>>,
    container: Single<&Transform, With<Container>>,
    mut commands: Commands,
    graphics: Res<ParticleGraphics>,
) {
    for p in particles
        .iter()
        .take(particles.count().saturating_sub(count.0))
    {
        commands.entity(p).despawn();
    }
    for _ in particles.iter().count()..count.0 {
        commands.spawn((
            ParticleDirection(StandardUniform.sample(&mut rng())),
            Mesh3d(graphics.mesh.clone()),
            MeshMaterial3d(graphics.material.clone()),
            Transform::from_translation(
                Cuboid::from_size(container.scale).sample_interior(&mut rng()),
            ),
        ));
    }
}

fn step_sim(
    mut particles: Query<(&mut Transform, &mut ParticleDirection), Without<Container>>,
    container: Single<&Transform, With<Container>>,
    velocity: Res<ParticleVelocity>,
    time: Res<Time>,
    mut measurements: ResMut<Measurements>,
) {
    let container_planes = Container::boundaries(container.scale);
    for (mut transform, mut direction) in &mut particles {
        let mut dist = time.delta_secs() * velocity.0;
        loop {
            let motion = Ray3d::new(transform.translation, direction.0);
            let nearest_hit = container_planes
                .into_iter()
                .filter_map(|(pos, plane)| {
                    motion
                        .intersect_plane(pos, plane)
                        .map(|dist| (dist, plane.normal))
                })
                .min_by(|(a, _), (b, _)| a.partial_cmp(b).unwrap());
            let Some((hit_dist, hit_normal)) = nearest_hit else {
                // No collision, just move the particle and break out of the loop.
                let delta = direction.0 * dist;
                transform.translation += delta;
                break;
            };
            if hit_dist > dist {
                // No collision within this time step, just move the particle and break out of the loop.
                let delta = direction.0 * dist;
                transform.translation += delta;
                break;
            }
            // Move the particle to the collision point.
            let delta = direction.0 * hit_dist;
            transform.translation += delta;
            dist -= hit_dist;
            // Reflect the velocity across the plane normal.
            direction.0 = direction.0.reflect(*hit_normal).try_into().unwrap();
            // Total momentum change: 2 * particle mass (1 for now) * dot(velocity, normal)
            let delta_momentum = 2.0 * velocity.0 * direction.0.dot(*hit_normal);
            measurements.hits.push_back(Hit {
                delta_momentum,
                hit_time_offset: time.elapsed(),
            });
        }
    }
}

fn sim_props_ui(
    mut ctx: EguiContexts,
    mut particle_count: ResMut<ParticleCount>,
    mut particle_velocity: ResMut<ParticleVelocity>,
    mut container: Single<&mut Transform, With<Container>>,
) -> Result<()> {
    egui::Window::new("Simulation Properties").show(ctx.ctx_mut()?, |ui| {
        ui.label("Particle Count");
        let mut count = particle_count.0;
        ui.add(egui::Slider::new(&mut count, 1..=100).text("Particle Count"));
        if count != particle_count.0 {
            // Only trigger change detection if the value actually changed, otherwise the UI will
            // make `update_particle_count` run every frame.
            particle_count.0 = count;
        }
        ui.label("Particle Velocity");
        ui.add(egui::Slider::new(&mut particle_velocity.0, 1.0..=10.0).text("Particle Velocity"));
        ui.label("Container Dimensions");
        ui.horizontal(|ui| {
            ui.label("X");
            ui.add(egui::Slider::new(&mut container.scale.x, 1.0..=10.0));
        });
        ui.horizontal(|ui| {
            ui.label("Y");
            ui.add(egui::Slider::new(&mut container.scale.y, 1.0..=10.0));
        });
        ui.horizontal(|ui| {
            ui.label("Z");
            ui.add(egui::Slider::new(&mut container.scale.z, 1.0..=10.0));
        });
    });
    Ok(())
}

fn clear_old_measurements(mut measurements: ResMut<Measurements>, time: Res<Time>) {
    while let Some(hit) = measurements.hits.front() {
        if hit.hit_time_offset + Duration::from_secs(10) > time.elapsed() {
            break;
        }
        measurements.hits.pop_front();
    }
}

fn sim_measurements_ui(
    mut ctx: EguiContexts,
    container: Single<&Transform, With<Container>>,
    measurements: Res<Measurements>,
) -> Result<()> {
    egui::Window::new("Measurements").show(ctx.ctx_mut()?, |ui| {
        let pressure = measurements
            .hits
            .iter()
            .map(|hit| hit.delta_momentum)
            .sum::<f32>()
            / (container.scale.x * container.scale.z * 2.0);
        ui.label(format!("Pressure: {pressure:.2}"));
    });
    Ok(())
}
