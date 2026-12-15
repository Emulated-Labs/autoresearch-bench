fn main() {
    let initialized = geo_render::initialize_display();
    println!("display initialized: {initialized}; origin: {:?}", geo_examples::projected_origin());
}
